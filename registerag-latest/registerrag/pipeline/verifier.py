"""
Cross-encoder verification layer.

Uses cross-encoder/ms-marco-MiniLM-L-6-v2 to rerank candidates.
NOT an LLM call — fast, cheap, batched.

The verifier:
  1. Takes (requirement_text, evidence_text) pairs
  2. Returns a rerank score per pair
  3. Top-k by score → labelled SUPPORT; rest → NEUTRAL

This is NOT a 3-class classifier (SUPPORT/NEUTRAL/REFUTE).
REFUTE detection is for Stage 4 conflict resolution.
Stage 1: SUPPORT vs NEUTRAL only.
"""
from __future__ import annotations
import logging
from typing import Optional

import numpy as np

from registerrag.config import Config
from registerrag.models import RegisterEntry, RetrievedCandidate, Requirement
from registerrag.pipeline.proof import binding_in_text

logger = logging.getLogger(__name__)

# Added to the ms-marco logit of candidates containing the requirement's binding
BINDING_BONUS = 0.30


def unit_context(unit) -> str:
    """
    Where a unit sits: "Title > Section > Subsection" (title omitted when the
    text already names it). Wikipedia sentences have no sections, so they get
    just the title, as before.
    """
    title = (getattr(unit, "document_title", "") or "").strip()
    parts = [] if (not title or title.lower() in unit.text.lower()) else [title]
    sec = [s for s in (getattr(unit, "section_path", None) or []) if s and s.lower() != title.lower()]
    return " > ".join(parts + sec[-2:])          # the two innermost headings are enough


def _with_title(unit) -> str:
    """Passage text as the cross-encoder sees it: '<context>: text' (see unit_context)."""
    ctx = unit_context(unit)
    return f"{ctx}: {unit.text}" if ctx else unit.text


class CrossEncoderVerifier:
    """
    Wraps a HuggingFace cross-encoder for relevance scoring.

    Parameters
    ----------
    model_name : e.g. "cross-encoder/ms-marco-MiniLM-L-6-v2"
    device : "cpu" | "cuda"
    batch_size : how many pairs to score in one forward pass
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str = "cpu",
        batch_size: int = 32,
    ) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError:
            raise ImportError("pip install sentence-transformers")
        logger.info("Loading cross-encoder: %s on %s", model_name, device)
        self.model = CrossEncoder(model_name, device=device)
        # Always score on the raw-logit scale. ms-marco cross-encoders already do
        # (Identity), but e.g. BAAI/bge-reranker-* default to a sigmoid (0..1), which
        # would break the logit-scale constants downstream (BINDING_BONUS 0.30,
        # answer_verify_threshold -2.0, confidence (score+10)/20).
        try:
            import torch
            if not isinstance(getattr(self.model, "activation_fn", None), torch.nn.Identity):
                logger.info("Cross-encoder %s: activation %s -> Identity (raw logits)",
                            model_name, type(getattr(self.model, "activation_fn", None)).__name__)
                self.model.activation_fn = torch.nn.Identity()
        except Exception as exc:  # pragma: no cover
            logger.warning("Could not set raw-logit activation: %s", exc)
        self.batch_size = batch_size
        self.query_mode = "step"         # see Config.rerank_query_mode
        self.parent_weight = 0.5
        self._question = ""
        self._reqs: dict = {}
        self._order: list = []
        self.last_queries: dict[str, str] = {}

    # ── Query modes (Config.rerank_query_mode) ────────────────────────────────
    def set_context(self, question: str, requirements: list) -> None:
        """Parent question + the question's steps, for the non-"step" query modes."""
        self._question = question or ""
        self._reqs = {r.id: r for r in requirements}
        self._order = [r.id for r in requirements]
        self.last_queries = {}

    def _ancestors(self, req) -> list:
        """All earlier steps req depends on (transitively), in plan order."""
        seen, stack = set(), list(req.depends_on)
        while stack:
            d = stack.pop()
            if d in seen or d not in self._reqs:
                continue
            seen.add(d)
            stack.extend(self._reqs[d].depends_on)
        return sorted((self._reqs[d] for d in seen),
                      key=lambda r: self._order.index(r.id) if r.id in self._order else 0)

    def _mode_query(self, mode: str, req, step_query: str, register: dict) -> str:
        from registerrag.pipeline.retriever import Retriever
        bindings = {rid: e.binding for rid, e in register.items() if e.binding}
        resolve = lambda text: Retriever._resolve_placeholders(text, bindings)

        def qa(r, arrow=False):
            q = resolve(r.information_need).strip()
            b = bindings.get(r.id, "").strip()
            if not b:
                return q
            return f"{q} → {b}" if arrow else f"{q} {b}."

        if mode == "combined":
            return step_query
        if mode == "parent_step":
            return f"{self._question} | {step_query}"
        if mode == "chain":
            return " ".join([qa(a) for a in self._ancestors(req)] + [step_query])
        if mode == "full":
            return " | ".join([self._question] + [qa(a, arrow=True) for a in self._ancestors(req)]
                              + [step_query])
        if mode == "triple":
            direct = [self._reqs[d] for d in req.depends_on if d in self._reqs]
            if not direct:
                return step_query
            if len(direct) == 1 and bindings.get(direct[0].id):
                # the reference to the direct step becomes "it"; others stay resolved
                step_it = Retriever._resolve_placeholders(
                    req.information_need, {**bindings, direct[0].id: "it"})
            else:
                step_it = step_query    # several inputs (e.g. comparisons): keep values
            return " ".join([qa(d) for d in direct] + [step_it])
        raise ValueError(f"unknown rerank_query_mode {mode!r}")

    def rerank(
        self,
        requirement: Requirement,
        candidates: list[RetrievedCandidate],
        top_k: int = 10,
        register: Optional[dict[str, RegisterEntry]] = None,
    ) -> list[RetrievedCandidate]:
        """
        Rerank `candidates` for `requirement`.

        Returns the top_k candidates sorted by rerank_score descending.
        Candidates in the top_k are labelled SUPPORT; rest NEUTRAL.

        Binding-presence bonus: if `register` already holds a binding for this
        requirement (e.g. on a Stage-2 gap-fill re-rank), candidates whose text
        contains that binding (case-insensitive substring) get +BINDING_BONUS.
        Root / first-pass requirements have no binding yet, so no bonus.
        """
        if not candidates:
            return []

        # Resolve [R1]-style references so the cross-encoder knows which entity
        # the step is about ("Where was [R1] born?" → "Where was Bob Seger born?"),
        # and prefix each passage with its article title so subject-less
        # sentences ("He was born in London.") carry their subject.
        query = requirement.information_need
        if register:
            from registerrag.pipeline.retriever import Retriever
            query = Retriever._resolve_placeholders(
                query, {rid: e.binding for rid, e in register.items() if e.binding}
            )
        mode = getattr(self, "query_mode", "step")
        if mode != "step" and self._question:
            query = self._mode_query(mode, requirement, query, register or {})
        self.last_queries[requirement.id] = query
        pairs = [(query, _with_title(c.unit)) for c in candidates]

        # Batch inference
        scores = self._score_pairs(pairs)
        if mode == "combined" and self._question:
            w = getattr(self, "parent_weight", 0.5)
            parent = self._score_pairs([(self._question, _with_title(c.unit)) for c in candidates])
            scores = [s + w * p for s, p in zip(scores, parent)]
            self.last_queries[requirement.id] = (
                f"{query}  [+ {w} x score vs parent: {self._question}]")

        for cand, score in zip(candidates, scores):
            cand.rerank_score = float(score)

        entry = register.get(requirement.id) if register else None
        binding = (entry.binding or "").strip().lower() if entry else ""
        if binding:
            for cand in candidates:
                if binding_in_text(binding, cand.unit.text):
                    cand.rerank_score += BINDING_BONUS
                    logger.info(
                        "Binding bonus +%.2f fired: req=%s binding='%s' unit_snippet='%s'",
                        BINDING_BONUS, requirement.id, entry.binding, cand.unit.text[:60],
                    )

        # Sort by rerank score
        sorted_cands = sorted(candidates, key=lambda c: c.rerank_score, reverse=True)

        # Label top_k as SUPPORT
        for i, cand in enumerate(sorted_cands):
            cand.verification = "SUPPORT" if i < top_k else "NEUTRAL"
            cand.rank = i + 1

        return sorted_cands

    def _score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Run cross-encoder inference in batches."""
        all_scores: list[float] = []
        for i in range(0, len(pairs), self.batch_size):
            batch = pairs[i : i + self.batch_size]
            batch_scores = self.model.predict(batch, show_progress_bar=False)
            if hasattr(batch_scores, "tolist"):
                batch_scores = batch_scores.tolist()
            all_scores.extend(batch_scores)
        return all_scores
