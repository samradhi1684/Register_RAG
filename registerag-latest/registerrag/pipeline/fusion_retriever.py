"""
Fusion retriever (config.retrieval_fusion = "rrf" | "score"): one clean ranking stack in place of
the legacy hybrid + RRF + boosts + post-cut injection (pipeline/retriever.py).

Per step:
  1. Query variants: the same up-to-3 queries as the legacy retriever (_build_query_variants).
  2. For every query, two first-stage lists over the WHOLE index, each fusion_list_depth deep
     (no early cut):
       BM25  : bm25s scores (same tokenisation as the index)
       dense : cosine of the bge embeddings
     How the two are joined depends on the mode:
       "rrf"   (Way A): no score mixing at all; BM25 and dense are separate ranked lists.
       "score" (Way B): one hybrid list per query: candidates = BM25 top-D ∪ dense top-D; for EVERY
                candidate both real scores are computed (no 0 for "not fetched"); both are
                min-max scaled over that same candidate set; hybrid = λ·dense + (1-λ)·BM25 with
                λ = fusion_score_lambda.
  3. Prior knowledge as ranked lists of their own (no score constants, no injection after a cut):
       - dependent step: the sentences of the earlier answer's article(s) (title match, as the
         legacy entity anchoring), ranked by dense similarity to the first query
       - root step: the sentences of the article(s) the step names (legacy root title anchoring)
       - question-scope fallback (scope_anchor_enabled) when neither applies, as before
     The legacy title boost and graph expansion are not used (the boost is this prior list;
     graph neighbours never survived the legacy cut).
  4. One Reciprocal Rank Fusion over all lists: score = Σ 1/(k + rank), k = fusion_rrf_k, rank 1 = best.
  5. One cut, after fusion: the top fusion_pool_k go to the cross-encoder (0 = no cut).

The lists of the last retrieve() per step are kept in self.last_lists for the trace.
"""
from __future__ import annotations
import logging

import numpy as np

from registerrag.models import RetrievedCandidate
from registerrag.pipeline.retriever import Retriever

logger = logging.getLogger(__name__)

TRACE_TOP = 10   # entries per list kept for the trace


class FusionRetriever(Retriever):
    def __init__(self, index, graph, config) -> None:
        super().__init__(index, graph, config)
        emb = np.asarray(index.get_embeddings(), dtype=np.float32)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        self._emb = emb / np.where(norms == 0, 1.0, norms)
        self._ids = list(index._unit_ids)
        self._pos = {u: i for i, u in enumerate(self._ids)}
        self.last_lists: dict[str, dict] = {}

    def set_question(self, question: str) -> list[str]:
        self.last_lists = {}
        return super().set_question(question)

    # ── first-stage scores over the whole index ──────────────────────────────
    def _bm25_all(self, query: str) -> np.ndarray:
        import bm25s
        toks = bm25s.tokenize([query], return_ids=False, show_progress=False)[0]
        if not toks:
            return np.zeros(len(self._ids), dtype=np.float32)
        vocab = getattr(self.index._bm25_retriever, "vocab_dict", None)
        if vocab is not None:
            toks = [t for t in toks if t in vocab]
            if not toks:
                return np.zeros(len(self._ids), dtype=np.float32)
        return np.asarray(self.index._bm25_retriever.get_scores(toks), dtype=np.float32)

    def _dense_all(self, query: str) -> np.ndarray:
        q = self._encoder.encode([query], normalize_embeddings=False)[0].astype(np.float32)
        q = q / (np.linalg.norm(q) or 1.0)
        return self._emb @ q

    @staticmethod
    def _top(scores: np.ndarray, depth: int, positive: bool = False) -> list[int]:
        depth = min(depth, len(scores))
        part = np.argpartition(-scores, depth - 1)[:depth]
        order = part[np.argsort(-scores[part], kind="stable")]
        if positive:
            order = order[scores[order] > 0]
        return [int(i) for i in order]

    def _query_lists(self, qi: int, query: str, depth: int, mode: str):
        """-> [(list name, [(unit idx, score)])], dense scores of the query."""
        bm = self._bm25_all(query)
        dn = self._dense_all(query)
        b_top = self._top(bm, depth, positive=True)
        d_top = self._top(dn, depth)
        if mode == "rrf":
            return [(f"Q{qi} BM25", [(i, float(bm[i])) for i in b_top]),
                    (f"Q{qi} dense", [(i, float(dn[i])) for i in d_top])], dn
        # Way B: real scores for every candidate, both min-max scaled over the same set
        cand = np.array(sorted(set(b_top) | set(d_top)), dtype=np.int64)
        b, d = bm[cand], dn[cand]

        def _mm(x):
            lo, hi = float(x.min()), float(x.max())
            return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)
        lam = float(getattr(self.config, "fusion_score_lambda", 0.5))
        hyb = lam * _mm(d) + (1.0 - lam) * _mm(b)
        order = np.argsort(-hyb, kind="stable")[:depth]
        return [(f"Q{qi} hybrid", [(int(cand[j]), float(hyb[j])) for j in order])], dn

    def _prior_list(self, units, dn: np.ndarray) -> list[tuple[int, float]]:
        idx = sorted({self._pos[u.unit_id] for u in units if u is not None and u.unit_id in self._pos},
                     key=lambda i: -dn[i])
        return [(i, float(dn[i])) for i in idx]

    # ── retrieve ─────────────────────────────────────────────────────────────
    def retrieve(self, requirement, register):
        cfg = self.config
        mode = getattr(cfg, "retrieval_fusion", "rrf")
        depth = int(getattr(cfg, "fusion_list_depth", 100))
        k = float(getattr(cfg, "fusion_rrf_k", 60))
        pool_k = int(getattr(cfg, "fusion_pool_k", 100))
        bindings = {rid: e.binding for rid, e in register.items() if e.is_supported and e.binding}

        variants = self._build_query_variants(requirement, bindings) if cfg.multi_query_enabled \
            else [self._build_base_query(requirement, bindings)]
        lists: list[tuple[str, list[tuple[int, float]]]] = []
        dn0 = None
        for qi, q in enumerate(variants, 1):
            qlists, dn = self._query_lists(qi, q, depth, mode)
            lists += qlists
            if dn0 is None:
                dn0 = dn

        # Prior knowledge, each as its own ranked list
        anchored = False
        if cfg.entity_anchor_enabled and requirement.depends_on:
            for rid in requirement.depends_on:
                units = self.anchor_units(bindings.get(rid, ""))
                if units:
                    anchored = True
                    titles = sorted({u.document_title for u in units})
                    lists.append((f"Prior: article of {rid} ({'; '.join(titles)})",
                                  self._prior_list(units, dn0)))
        if getattr(cfg, "root_title_anchor_enabled", True) and not requirement.depends_on:
            for t in self.mentioned_titles(requirement.information_need):
                anchored = True
                lists.append((f"Prior: article named in step ({t})",
                              self._prior_list(self._docs_by_title()[t], dn0)))
        if not anchored and self._question_scopes:
            units = [u for name in self._question_scopes
                     for d in self._scope_matcher().scopes.get(name, [])
                     for u in self._units_by_doc().get(d, [])]
            if units:
                lists.append(("Prior: question scope", self._prior_list(units, dn0)))

        # One RRF over every list
        fused: dict[int, float] = {}
        src: dict[int, list[str]] = {}
        for name, lst in lists:
            short = name.split(" (")[0]
            for r, (i, _s) in enumerate(lst, 1):
                fused[i] = fused.get(i, 0.0) + 1.0 / (k + r)
                src.setdefault(i, []).append(f"{short}#{r}")
        order = sorted(fused, key=lambda i: -fused[i])
        pool = order[:pool_k] if pool_k > 0 else order

        cands = []
        for r, i in enumerate(pool, 1):
            unit = self.index.get_unit(self._ids[i])
            if unit is not None:
                cands.append(RetrievedCandidate(unit=unit, hybrid_score=fused[i], rank=r))

        uid = lambda i: self._ids[i]
        txt = lambda i: (self.index.get_unit(self._ids[i]).text if self.index.get_unit(self._ids[i]) else "")
        self.last_lists[requirement.id] = {
            "mode": mode, "depth": depth, "rrf_k": k, "pool_k": pool_k,
            "lambda": getattr(cfg, "fusion_score_lambda", None) if mode == "score" else None,
            "queries": list(variants),
            "union": len(fused), "pool": len(cands),
            "lists": [(name, [(uid(i), s, txt(i)) for i, s in lst[:TRACE_TOP]], len(lst),
                       [uid(i) for i, _ in lst]) for name, lst in lists],
            "fused": [(uid(i), fused[i], src[i], txt(i)) for i in order[:TRACE_TOP]],
            "fused_rank": {uid(i): r for r, i in enumerate(order, 1)},
            "doc_of": {uid(i): self.index.get_unit(uid(i)).document_id for i in order
                       if self.index.get_unit(uid(i)) is not None},
        }
        return cands
