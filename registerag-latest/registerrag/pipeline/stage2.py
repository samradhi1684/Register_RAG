"""
Stage 2 orchestrator — RegisterRAG with gap filling, eviction, and answer verification.

Pipeline per question
─────────────────────
1.  compile_requirements                       (LLM call #1)
2.  topological_sort requirements
3.  First pass — for each requirement in topo order:
      a. retrieve candidates (hybrid + 1-hop graph)
      b. rerank with cross-encoder
      c. write to register  (eviction enforced if over budget)
4.  Gap detection — find requirements with missing / low-confidence bindings
5.  Gap-fill loop (up to gap_fill_max_iter iterations):
      for each gap requirement:
        a. build bridge query  (substitute resolved dep bindings)
        b. retrieve with boosted top_k
        c. rerank
        d. update register (was_gap_fill=True)
      break early if no gaps remain
6.  build proof certificate (greedy set cover)
7.  order register entries by utility for generator
8.  generate answer  (LLM call #2 … #2+retries)
9.  answer verification + retry (cross-encoder, up to answer_verify_max_retries)
10. log MD trace + metrics

LLM calls: 2 baseline + up to answer_verify_max_retries extra (default = 3 max).
"""
from __future__ import annotations
import dataclasses
import logging
import time

from registerrag.config import Config
from registerrag.corpus.graph import EvidenceGraph
from registerrag.corpus.indexer import HybridIndex
from registerrag.models import (
    EvidenceUnit, ProofCertificate, QuestionResult,
    RegisterEntry, Requirement, RetrievedCandidate,
)
from registerrag.pipeline.compiler import compile_requirements, topological_order
from registerrag.pipeline.generator import generate_answer_stage2
from registerrag.pipeline.proof import build_proof_certificate
from registerrag.pipeline.register import RegisterManager
from registerrag.pipeline.retriever import Retriever
from registerrag.pipeline.verifier import CrossEncoderVerifier

logger = logging.getLogger(__name__)


class Stage2Pipeline:
    """
    Stage 2: adds gap filling, register eviction, ordered context, and
    answer verification on top of the Stage 1 single-pass pipeline.

    Parameters
    ----------
    index    : pre-built HybridIndex
    graph    : pre-built EvidenceGraph
    verifier : pre-loaded CrossEncoderVerifier
    nlp      : spaCy model (for RegisterManager binding extraction)
    config   : Config
    runs_dir : where to write per-question MD traces
    """

    def __init__(
        self,
        index: HybridIndex,
        graph: EvidenceGraph,
        verifier: CrossEncoderVerifier,
        nlp,
        config: Config,
        runs_dir: str,
        llm_client=None,
    ) -> None:
        self.index = index
        self.graph = graph
        self.verifier = verifier
        self.config = config
        self.runs_dir = runs_dir
        self.llm_client = llm_client  # for LLM binding extraction (optional)
        if getattr(config, "retrieval_fusion", "legacy") != "legacy":
            from registerrag.pipeline.fusion_retriever import FusionRetriever
            self.retriever = FusionRetriever(index, graph, config)
        else:
            self.retriever = Retriever(index, graph, config)
        self.register_mgr = RegisterManager(config, nlp)
        self._par_index = None     # paragraph key -> its sentences in order (support_window)
        self._window_ids = {}      # step id -> {hit unit id -> unit ids shown with it}
        self._fallback = {}        # step id -> neighbour-fallback outcome (support_window_fallback)
        self._skipped = {}         # step id -> why it was not searched (halt_on_missing)

    # ─────────────────────────────────────────────────────────────────────────
    # Public
    # ─────────────────────────────────────────────────────────────────────────

    # Settings of the second attempt made by replan_on_failure
    _REPLAN_OVERRIDES = {
        "planner_nested_rules_enabled": True,
        "planner_identity_collapse_enabled": True,
        "answer_context_per_step": 1,
    }

    def run_question(
        self,
        question_id: str,
        question: str,
        gold_answer: str,
        supporting_facts: list,
    ) -> QuestionResult:
        """
        With replan_on_failure: if the first attempt leaves a step unsupported or
        the answer is a refusal, re-run the question once with the inside-out
        planner (_REPLAN_OVERRIDES). The second answer is used only if every one
        of its steps is supported; otherwise the first answer stands. Costs
        (LLM calls, tokens, latency) of both attempts are counted.
        """
        result = self._run_question_attempts(question_id, question, gold_answer, supporting_facts)
        if getattr(self.config, "parent_query_fallback", False) and not self._complete(result):
            self._parent_fallback(result, question, gold_answer, supporting_facts)
        return result

    def _run_question_attempts(self, question_id, question, gold_answer, supporting_facts) -> QuestionResult:
        first = self._run_once(question_id, question, gold_answer, supporting_facts)
        if not getattr(self.config, "replan_on_failure_enabled", False) or self._complete(first):
            return first
        saved = {k: getattr(self.config, k) for k in self._REPLAN_OVERRIDES}
        try:
            for k, v in self._REPLAN_OVERRIDES.items():
                setattr(self.config, k, v)
            second = self._run_once(question_id + "__replan", question, gold_answer, supporting_facts)
        finally:
            for k, v in saved.items():
                setattr(self.config, k, v)
        use = second if self._complete(second) else first
        use.question_id = question_id
        use.latency_s = first.latency_s + second.latency_s
        use.llm_calls = first.llm_calls + second.llm_calls
        for k in ("llm_requests", "prompt_tokens", "completion_tokens", "total_tokens"):
            setattr(use, k, getattr(first, k, 0) + getattr(second, k, 0))
        logger.info("[%s] replan on failure: first=%r second=%r -> using %s",
                    question_id, first.predicted_answer, second.predicted_answer,
                    "second" if use is second else "first")
        return use

    @staticmethod
    def _complete(r: QuestionResult) -> bool:
        from registerrag.pipeline.generator import _REFUSAL
        return (r.supported_requirements >= r.requirements_count
                and not _REFUSAL.search(r.predicted_answer or ""))

    def _run_once(
        self,
        question_id: str,
        question: str,
        gold_answer: str,
        supporting_facts: list,
    ) -> QuestionResult:
        t0 = time.time()
        from registerrag.llm_cache import usage_snapshot
        usage0 = usage_snapshot()
        total_llm_calls = 0
        self.register_mgr.reset()
        self._window_ids = {}
        self._fallback = {}
        self._step_checks = {}
        self.register_mgr.set_question(question)
        self.retriever.set_question(question)

        # ── Step 1–2: compile + sort ──────────────────────────────────────────
        n_hops, calls = self._hop_target(question_id, question)
        total_llm_calls += calls
        gold = self._gold_plan(question_id)
        if gold is not None:
            # gold_plan_path (observation only): the dataset's own step questions replace the planner
            requirements, calls = gold, 0
        else:
            requirements, calls = compile_requirements(question, self.config, n_hops=n_hops)
        total_llm_calls += calls
        plan_check = None
        if gold is None and getattr(self.config, "plan_check_enabled", False):
            from registerrag.pipeline.plan_check import fix_plan
            requirements, calls, plan_check = fix_plan(question, requirements, self.config)
            total_llm_calls += calls
        ordered_reqs = topological_order(requirements)
        self._last_answer_type = ordered_reqs[-1].expected_answer_type if ordered_reqs else "fact"
        if hasattr(self.verifier, "set_context"):
            self.verifier.query_mode = getattr(self.config, "rerank_query_mode", "step")
            self.verifier.parent_weight = getattr(self.config, "rerank_parent_weight", 0.5)
            self.verifier.set_context(question, ordered_reqs)

        # ── Step 3: first pass (priority-ordered scheduling) ─────────────────
        # Always process requirements whose deps are resolved first.
        # Among ready requirements, pick the one with the most urgent downstream
        # deps (most other reqs waiting on it → process it first).
        all_candidates: dict[str, list[RetrievedCandidate]] = {}
        unit_pool: dict[str, EvidenceUnit] = {}

        resolved_ids: set[str] = set()
        unsupported = list(ordered_reqs)
        processing_order: list[Requirement] = []

        while unsupported:
            ready = [r for r in unsupported if all(d in resolved_ids for d in r.depends_on)]
            if not ready:
                ready = unsupported[:1]  # circular / unresolvable — force progress

            def _urgency(req: Requirement) -> int:
                return sum(1 for r in unsupported if req.id in r.depends_on)

            ready.sort(key=_urgency, reverse=True)
            chosen = ready[0]
            processing_order.append(chosen)
            unsupported.remove(chosen)
            resolved_ids.add(chosen.id)

        # halt_on_missing: steps are solved strictly in plan order; once a step finds no
        # answer, every later step is skipped (no search) — see _halt_note
        halt = getattr(self.config, "halt_on_missing", False)
        if halt:
            processing_order = list(ordered_reqs)
        self._skipped = {}
        stopped_at = None
        for req in processing_order:
            if stopped_at is not None:
                self._skipped[req.id] = f"skipped: {stopped_at} found no answer"
                continue
            candidates = self.retriever.retrieve(req, self.register_mgr.entries)
            ranked = self._rerank(req, candidates)
            entry, ranked = self._add(req, ranked, ordered_reqs)
            all_candidates[req.id] = ranked
            for c in ranked:
                unit_pool[c.unit.unit_id] = c.unit
            if halt and not entry.is_supported:
                stopped_at = req.id

        # ── Step 4–5: gap detection + iterative gap filling ───────────────────
        gap_fill_stats = {"iterations": 0, "gaps_filled": 0}

        if self.config.gap_fill_enabled:
            for iteration in range(self.config.gap_fill_max_iter):
                gaps = self.register_mgr.gaps(ordered_reqs)
                if not gaps:
                    break  # all requirements satisfied

                gap_fill_stats["iterations"] += 1
                logger.debug(
                    "[%s] Gap-fill iteration %d: %d gaps — %s",
                    question_id, iteration + 1, len(gaps),
                    [g.id for g in gaps],
                )

                for gap_req in gaps:
                    bridge_query = self._build_bridge_query(gap_req, ordered_reqs)
                    # Boost top_k for gap retrieval
                    orig_top_k = self.config.top_k_initial
                    self.config.top_k_initial = orig_top_k + self.config.gap_fill_top_k_boost
                    gap_candidates = self.retriever.retrieve(gap_req, self.register_mgr.entries)
                    self.config.top_k_initial = orig_top_k  # restore

                    gap_ranked = self._rerank(gap_req, gap_candidates)
                    old_entry = self.register_mgr.get(gap_req.id)
                    new_entry, gap_ranked = self._add(gap_req, gap_ranked, ordered_reqs, gap=True)

                    # Update unit pool + candidate record
                    all_candidates[gap_req.id] = gap_ranked
                    for c in gap_ranked:
                        unit_pool[c.unit.unit_id] = c.unit

                    # Count as filled if we improved on the old entry
                    old_conf = old_entry.confidence if old_entry else 0.0
                    if new_entry.is_supported and new_entry.confidence > old_conf:
                        gap_fill_stats["gaps_filled"] += 1
                        logger.debug(
                            "[%s] Gap filled: %s  binding=%r  conf=%.2f → %.2f",
                            question_id, gap_req.id,
                            new_entry.binding, old_conf, new_entry.confidence,
                        )

        if getattr(self.config, "backtrack_enabled", False):
            self._backtrack(ordered_reqs, all_candidates, unit_pool)

        if getattr(self.config, "replan_enabled", False):
            total_llm_calls += self._replan_missing(question, ordered_reqs, all_candidates, unit_pool)

        if gap_fill_stats["iterations"] > 0:
            logger.debug(
                "[%s] Gap fill: %d iterations, %d gaps filled",
                question_id, gap_fill_stats["iterations"], gap_fill_stats["gaps_filled"],
            )

        # ── Step 6: proof certificate ─────────────────────────────────────────
        proof = build_proof_certificate(
            self.register_mgr.entries, unit_pool, all_candidates=all_candidates
        )

        # ── Step 7: order register entries for generator ──────────────────────
        ordered_pairs = self.register_mgr.ordered_entries(ordered_reqs, ordered_reqs)

        # ── Step 8–9: generate + verify ───────────────────────────────────────
        # Evidence for yes/no and description answers, which answer from all
        # findings together: each step's binding passages, then the top
        # reranked SUPPORT passages of every step, interleaved by rank.
        extra_units = [
            unit_pool[uid]
            for e in self.register_mgr.entries.values()
            for uid in e.supporting_unit_ids
            if uid in unit_pool
        ]
        per_req = [
            [c.unit for c in all_candidates.get(r.id, []) if c.verification == "SUPPORT"][:4]
            for r in ordered_reqs
        ]
        for i in range(4):
            extra_units.extend(lst[i] for lst in per_req if i < len(lst))
        missing_units = []
        if getattr(self.config, "missing_step_evidence_enabled", False):
            k = self.config.missing_step_evidence_k
            for r in ordered_reqs:
                e = self.register_mgr.get(r.id)
                if e is None or not e.is_supported:
                    missing_units.extend(
                        [c.unit for c in all_candidates.get(r.id, []) if c.verification == "SUPPORT"][:k])
        # Wider answer context (answer_context_per_step): each step's top-n reranked
        # SUPPORT passages, interleaved by rank (step 1 #1, step 2 #1, …, step 1 #2, …)
        context_units = []
        n_ctx = int(getattr(self.config, "answer_context_per_step", 0) or 0)
        if n_ctx > 0:
            for i in range(n_ctx):
                context_units.extend(lst[i] for lst in per_req if i < len(lst))
        # Full-question fallback (ported from query_fallback_bundle, full_query_fallback_enabled):
        # if the final step has no answer or confidence < threshold, the whole question is also
        # searched and reranked as a pseudo-step "Q" (no extraction). The answer call then sees
        # proof units + the top-k full-question SUPPORT passages + every step's passages
        # (deduped, capped); the step answers stay in the prompt, nothing is replaced.
        full_query = None
        combined_units = None
        if getattr(self.config, "full_query_fallback_enabled", False) and ordered_reqs:
            last = ordered_reqs[-1]
            fe = self.register_mgr.get(last.id)
            conf = fe.confidence if (fe is not None and fe.is_supported) else 0.0
            thr = self.config.full_query_fallback_threshold
            if conf < thr:
                qreq = Requirement(id="Q", information_need=question, depends_on=[],
                                   expected_answer_type="fact")
                q_cands = self._rerank(qreq, self.retriever.retrieve(qreq, self.register_mgr.entries))
                q_units = [c.unit for c in q_cands if c.verification == "SUPPORT"][
                    :self.config.full_query_fallback_k]
                for c in q_cands:
                    unit_pool[c.unit.unit_id] = c.unit
                from registerrag.pipeline.generator import _dedupe_units
                combined_units = _dedupe_units(list(proof.units) + q_units + extra_units)[
                    :self.config.full_query_max_units]
                extra_units = list(extra_units) + q_units     # clause-kind answers read extra_units
                full_query = {"final_step": last.id, "confidence": round(conf, 3), "threshold": thr,
                              "candidates": q_cands, "n_combined": len(combined_units)}
                logger.info("[%s] full-question fallback: final step %s conf=%.2f < %.2f -> +%d passages",
                            question_id, last.id, conf, thr, len(q_units))
        shown = []
        answer, calls = generate_answer_stage2(
            question,
            ordered_reqs,
            self.register_mgr.entries,
            proof,
            self.config,
            ordered_pairs=ordered_pairs,
            verifier=self.verifier,
            extra_units=extra_units,
            missing_units=missing_units,
            context_units=context_units or None,
            shown_out=shown,
            combined_units=combined_units,
        )
        total_llm_calls += calls
        # Evidence actually shown to the generator (main call + any repair call), deduped
        answer_unit_ids = list(dict.fromkeys(u.unit_id for u in shown)) or [u.unit_id for u in proof.units]

        latency = time.time() - t0

        # ── Step 10: evaluate ─────────────────────────────────────────────────
        from registerrag.evaluation.metrics import exact_match, token_f1, doc_recall_score
        em = exact_match(answer, gold_answer)
        f1 = token_f1(answer, gold_answer)
        recall = doc_recall_score(unit_pool, supporting_facts, self.index)

        from registerrag.evaluation.failure import classify_failure
        failure_type = classify_failure(
            em, recall, gold_answer, [u.text for u in proof.units]
        )

        # ── Step 10b: write MD trace ──────────────────────────────────────────
        from registerrag.tracing.trace import write_trace
        trace_path = write_trace(
            runs_dir=self.runs_dir,
            question_id=question_id,
            question=question,
            gold_answer=gold_answer,
            predicted_answer=answer,
            requirements=ordered_reqs,
            all_candidates=all_candidates,
            register=self.register_mgr.entries,
            proof=proof,
            em=em,
            f1=f1,
            doc_recall=recall,
            failure_type=failure_type,
            latency_s=latency,
            llm_calls=total_llm_calls,
            rerank_queries=dict(getattr(self.verifier, "last_queries", {}) or {}),
            windows=dict(self._window_ids) or None,
            fallback=dict(self._fallback) or None,
            plan_check=plan_check,
            skipped=dict(self._skipped) or None,
            retrieval_lists=dict(getattr(self.retriever, "last_lists", {}) or {}) or None,
            gold_docs={d for sf in (supporting_facts or []) if isinstance(sf, dict)
                       for d in sf.get("doc_ids", [])},
        )

        if full_query and trace_path:
            lines = ["", "## Full-question fallback", "",
                     f"*Final step {full_query['final_step']} confidence {full_query['confidence']:.2f} < "
                     f"{full_query['threshold']}: the whole question was searched too; the answer call received "
                     f"{full_query['n_combined']} passages (proof, full-question top passages, step passages).*", "",
                     f"- Full-question query: {question}", "",
                     "| # | CE score | label | sentence |", "|---|---|---|---|"]
            for i, c in enumerate(full_query["candidates"][:10], 1):
                t = (c.unit.text or "").replace("|", "\\|").replace("\n", " ")[:220]
                lines.append(f"| {i}. | {c.rerank_score:.2f} | {c.verification} | ({c.unit.document_title}) {t} |")
            try:
                with open(trace_path, "a", encoding="utf-8") as f:
                    f.write("\n".join(lines) + "\n")
            except OSError:
                pass

        if self._step_checks and trace_path:
            lines = ["", "## Step Answer Checks", "",
                     "| Step | Answer | Check | Alternatives tried (accepted?) | Kept |", "|---|---|---|---|---|"]
            for rid, c in self._step_checks.items():
                tried = "; ".join(f"{a} ({'yes' if ok else 'no'})" for a, ok in c["tried"]) or "-"
                lines.append(f"| {rid}. | {c['answer']} | {'ACCEPT' if c['accepted'] else 'REJECT'} | "
                             f"{tried} | {c['result'] if c['result'] else 'NOT FOUND'} |")
            try:
                with open(trace_path, "a", encoding="utf-8") as f:
                    f.write("\n".join(lines) + "\n")
            except OSError:
                pass

        supported_reqs = sum(
            1 for e in self.register_mgr.entries.values() if e.is_supported
        )

        result = QuestionResult(
            question_id=question_id,
            question=question,
            gold_answer=gold_answer,
            predicted_answer=answer,
            em=em,
            f1=f1,
            doc_recall=recall,
            failure_type=failure_type,
            latency_s=latency,
            llm_calls=total_llm_calls,
            requirements_count=len(requirements),
            supported_requirements=supported_reqs,
            proof_units_count=len(proof.units),
            trace_path=trace_path,
            proof_unit_ids=[u.unit_id for u in proof.units],
            answer_unit_ids=answer_unit_ids,
            hop_target=n_hops,
            plan_check=plan_check,
            skipped_steps=sorted(self._skipped) or None,
            step_checks=dict(self._step_checks) or None,
            full_query=({k: v for k, v in full_query.items() if k != "candidates"} if full_query else None),
        )
        usage1 = usage_snapshot()
        d = {k: usage1.get(k, 0) - usage0.get(k, 0) for k in ("requests", "prompt_tokens", "completion_tokens")}
        result.llm_requests = d["requests"]
        result.prompt_tokens = d["prompt_tokens"]
        result.completion_tokens = d["completion_tokens"]
        result.total_tokens = d["prompt_tokens"] + d["completion_tokens"]

        logger.info(
            "[%s] EM=%.0f F1=%.2f recall=%.2f latency=%.1fs llm=%d %s"
            "  gap_iters=%d filled=%d",
            question_id, em, f1, recall, latency, total_llm_calls, failure_type,
            gap_fill_stats["iterations"], gap_fill_stats["gaps_filled"],
        )
        return result

    # ─────────────────────────────────────────────────────────────────────────
    # Private
    # ─────────────────────────────────────────────────────────────────────────

    # ─────────────────────────────────────────────────────────────────────────
    # Rerank + neighbour windows (support_window)
    # ─────────────────────────────────────────────────────────────────────────

    def _gold_plan(self, question_id: str):
        """gold_plan_path: the dataset's step questions for this question as Requirements
        (MuSiQue question_decomposition, '#k' -> '[Rk]'); None when off or not listed."""
        path = getattr(self.config, "gold_plan_path", "")
        if not path:
            return None
        if getattr(self, "_gold_plans", None) is None:
            import json
            with open(path, encoding="utf-8") as f:
                self._gold_plans = json.load(f)
        steps = self._gold_plans.get(question_id.split("__replan")[0])
        if not steps:
            return None
        return [Requirement(id=st["id"], information_need=st["information_need"],
                            depends_on=list(st["depends_on"]),
                            expected_answer_type=st.get("expected_answer_type", "fact"))
                for st in steps]

    def _hop_target(self, question_id: str, question: str) -> tuple[int, int]:
        """Hops the planner is asked for (hop_count_mode) -> (n or 0, llm calls)."""
        mode = getattr(self.config, "hop_count_mode", "off") or "off"
        if mode == "predict":
            from registerrag.pipeline.compiler import predict_hops
            return predict_hops(question, self.config)
        if mode == "oracle":
            if getattr(self, "_hop_oracle", None) is None:
                import json
                with open(self.config.hop_oracle_path, encoding="utf-8") as f:
                    self._hop_oracle = json.load(f)
            return int(self._hop_oracle.get(question_id.split("__replan")[0], 0)), 0
        return 0, 0

    def _parent_fallback(self, result: QuestionResult, question: str, gold_answer: str,
                         supporting_facts: list) -> None:
        """parent_query_fallback: only when the final answer is incomplete (a step found no
        answer, or the answer is a refusal; same test as replan_on_failure), the whole question
        is run as one step through the same step process: retrieval -> cross-encoder ->
        binding extraction (incl. neighbour fallback) -> answer call. If that step finds an
        answer, it replaces the answer; otherwise the result is left as it was."""
        from registerrag.llm_cache import usage_snapshot
        from registerrag.pipeline.generator import _REFUSAL
        from registerrag.evaluation.metrics import exact_match, token_f1
        t0, usage0 = time.time(), usage_snapshot()
        self.register_mgr.reset()
        self._window_ids, self._fallback, self._skipped = {}, {}, {}
        self.register_mgr.set_question(question)
        self.retriever.set_question(question)
        req = Requirement(id="R1", information_need=question, depends_on=[],
                          expected_answer_type=getattr(self, "_last_answer_type", "fact") or "fact")
        if hasattr(self.verifier, "set_context"):
            self.verifier.set_context(question, [req])
        all_candidates, unit_pool = {}, {}
        entry, ranked = self._run_step(req, [req], all_candidates, unit_pool)
        info = {"tried": True, "found": bool(entry.is_supported), "binding": entry.binding,
                "previous_answer": result.predicted_answer, "used": False, "answer": None}
        calls, shown = 0, []
        if entry.is_supported:
            proof = build_proof_certificate(self.register_mgr.entries, unit_pool, all_candidates=all_candidates)
            answer, calls = generate_answer_stage2(
                question, [req], self.register_mgr.entries, proof, self.config,
                ordered_pairs=self.register_mgr.ordered_entries([req], [req]),
                verifier=self.verifier,
                extra_units=[unit_pool[u] for u in entry.supporting_unit_ids if u in unit_pool],
                shown_out=shown,
            )
            if not answer or _REFUSAL.search(answer):
                answer = entry.binding
            info.update(used=True, answer=answer)
            result.predicted_answer = answer
            result.em = exact_match(answer, gold_answer)
            result.f1 = token_f1(answer, gold_answer)
            result.proof_unit_ids = [u.unit_id for u in proof.units]
            result.proof_units_count = len(proof.units)
            result.answer_unit_ids = (list(dict.fromkeys(u.unit_id for u in shown))
                                      or result.proof_unit_ids)
        result.parent_fallback = info
        usage1 = usage_snapshot()
        d = {k: usage1.get(k, 0) - usage0.get(k, 0) for k in ("requests", "prompt_tokens", "completion_tokens")}
        result.llm_requests = (result.llm_requests or 0) + d["requests"]
        result.prompt_tokens = (result.prompt_tokens or 0) + d["prompt_tokens"]
        result.completion_tokens = (result.completion_tokens or 0) + d["completion_tokens"]
        result.total_tokens = (result.total_tokens or 0) + d["prompt_tokens"] + d["completion_tokens"]
        result.llm_calls += calls
        result.latency_s += time.time() - t0
        self._append_parent_trace(result.trace_path, req, ranked, entry, info)
        logger.info("[%s] parent-query fallback: found=%s binding=%r answer %r -> %r",
                    result.question_id, info["found"], entry.binding,
                    info["previous_answer"], result.predicted_answer)

    @staticmethod
    def _append_parent_trace(path, req, ranked, entry, info) -> None:
        """Adds a 'Parent-Query Fallback' section to the end of the question's trace. Headings
        and rows use the same style as 'Ranking Stages' so trace parsers skip it."""
        if not path:
            return
        lines = ["", "## Parent-Query Fallback", "",
                 "*The steps left the answer incomplete, so the whole question was run as one step.*", "",
                 f"- Query: {req.information_need}",
                 f"- Found: {'yes' if info['found'] else 'no'}"
                 + (f" — binding: **{entry.binding}**" if info["found"] else ""),
                 f"- Previous answer: {info['previous_answer']!r}",
                 f"- Answer used: {info['answer']!r}" if info["used"] else "- Answer left as it was", "",
                 "#### Cross-encoder top 10 for the whole question", "",
                 "| # | CE score | label | sentence |", "|---|---|---|---|"]
        for i, c in enumerate(ranked[:10], 1):
            t = (c.unit.text or "").replace("|", "\\|").replace("\n", " ")[:220]
            lines.append(f"| {i}. | {c.rerank_score:.2f} | {c.verification} | ({c.unit.document_title}) {t} |")
        try:
            with open(path, "a", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        except OSError:
            pass

    def _rerank(self, req, candidates):
        ranked = self.verifier.rerank(req, candidates, top_k=self.config.top_k_final,
                                      register=self.register_mgr.entries)
        w = int(getattr(self.config, "support_window", 0) or 0)
        return self._widen(ranked, w, req.id) if w else ranked

    def _add(self, req, ranked, reqs, gap=False):
        """_add_raw, then (step_answer_check) the step's answer is checked; see _check_step."""
        entry, ranked = self._add_raw(req, ranked, reqs, gap=gap)
        if getattr(self.config, "step_answer_check", False) and entry.is_supported and entry.binding:
            entry = self._check_step(req, entry, ranked)
        return entry, ranked

    _CHECK_SYSTEM = (
        "You check one step of a multi-step question. The step was answered from a passage.\n"
        "ACCEPT if both hold:\n"
        "1. The proposed answer is the kind of thing the step asks for: a county for 'which county', "
        "a date or year for 'when', an abbreviation for 'what abbreviation', a person for 'who', "
        "a number for 'how many', a place for 'where'.\n"
        "2. The passage states it as the answer for the entity the step is about.\n"
        "REJECT if it is a different kind of thing, an event or phrase instead of the value asked for, "
        "about a different entity, or not stated in the passage.\n"
        "Reply with one word: ACCEPT or REJECT."
    )

    def _step_ok(self, req, binding: str, unit_id: str, ranked) -> bool:
        from registerrag.llm_client import call_llm
        from registerrag.pipeline.retriever import Retriever
        known = {rid: e.binding for rid, e in self.register_mgr.entries.items() if e.binding}
        need = Retriever._resolve_placeholders(req.information_need, known)
        unit = next((c.unit for c in ranked if c.unit.unit_id == unit_id), None)
        if unit is None:
            unit = next((u for u in self.index.units if u.unit_id == unit_id), None)
        passage = f"({unit.document_title}) {unit.text[:900]}" if unit is not None else "(not available)"
        msg = [{"role": "system", "content": self._CHECK_SYSTEM},
               {"role": "user", "content": f"Step: {need}\nPassage: {passage}\nProposed answer: {binding}"}]
        try:
            text, _ = call_llm(msg, self.config, max_tokens=8)
        except Exception as exc:                      # a failed check never blocks the step
            logger.warning("step check failed: %s", exc)
            return True
        return "REJECT" not in (text or "").upper()

    def _check_step(self, req, entry, ranked):
        """step_answer_check: an LLM call checks the step's answer (right kind of value, stated for
        this entity in its source passage). If rejected, the step's alternative answers (list items,
        values from its next SUPPORT passages) are tried in order and the first accepted one is kept.
        If none is accepted, the step becomes NOT FOUND, so backtracking can try the earlier step's
        alternatives and the second attempt (replan) can run."""
        uid = entry.supporting_unit_ids[0] if entry.supporting_unit_ids else ""
        log = {"answer": entry.binding, "accepted": True, "tried": [], "result": entry.binding}
        self._step_checks[req.id] = log
        if self._step_ok(req, entry.binding, uid, ranked):
            return entry
        log["accepted"] = False
        width = int(getattr(self.config, "step_check_alternatives", 3))
        alts = self.register_mgr.alternative_bindings(
            req, ranked, llm_client=self.llm_client,
            max_calls=getattr(self.config, "backtrack_extract_calls", 3))[:width]
        for alt, auid in alts:
            ok = self._step_ok(req, alt, auid, ranked)
            log["tried"].append([alt, ok])
            if ok:
                self.register_mgr.rebind(req.id, alt, auid)
                log["result"] = alt
                logger.info("Step check: %s %r rejected -> %r accepted", req.id, entry.binding, alt)
                return self.register_mgr.get(req.id)
        missing = dataclasses.replace(entry, binding="", status="missing", confidence=0.0)
        self.register_mgr._entries[req.id] = missing
        log["result"] = None
        logger.info("Step check: %s %r rejected, no alternative accepted -> NOT FOUND", req.id, entry.binding)
        return missing

    def _add_raw(self, req, ranked, reqs, gap=False):
        """register_mgr.add, plus the neighbour fallback (support_window_fallback): only when the
        step found no valid answer in its top sentences, extraction is re-run with every SUPPORT
        sentence shown inside its neighbour window. The result is kept only if that finds an
        answer; otherwise the step is left exactly as it was. -> (entry, candidates used)"""
        entry = self.register_mgr.add(req, ranked, reqs, was_gap_fill=gap, llm_client=self.llm_client)
        w = int(getattr(self.config, "support_window_fallback", 0) or 0)
        if (not w or getattr(self.config, "support_window", 0) or entry.is_supported
                or not any(c.verification == "SUPPORT" for c in ranked)):
            return entry, ranked
        before = self.register_mgr.snapshot()
        prev_windows = self._window_ids.pop(req.id, None)
        wide = self._widen(ranked, w, req.id)
        new = self.register_mgr.add(req, wide, reqs, was_gap_fill=gap, llm_client=self.llm_client)
        if new.is_supported:
            self._fallback[req.id] = f"recovered: {new.binding}"
            logger.info("Neighbour fallback: req=%s recovered binding='%s'", req.id, new.binding)
            return new, wide
        self.register_mgr.restore(before)
        self._window_ids.pop(req.id, None)
        if prev_windows is not None:
            self._window_ids[req.id] = prev_windows
        self._fallback[req.id] = "tried, no answer (step left as it was)"
        return entry, ranked

    @staticmethod
    def _par_key(u) -> str:
        """Paragraph of a sentence unit: 'qid__p3' for 'qid__p3__s2', else its document."""
        uid = u.unit_id
        return uid.rsplit("__s", 1)[0] if "__s" in uid else u.document_id

    def _paragraph(self, unit) -> list:
        if self._par_index is None:
            groups: dict[str, list] = {}
            for u in self.index.units:
                groups.setdefault(self._par_key(u), []).append(u)
            for g in groups.values():
                g.sort(key=lambda u: u.sentence_idx)
            self._par_index = groups
        return self._par_index.get(self._par_key(unit), [unit])

    def _window(self, unit, w: int, max_chars: int) -> list:
        """The hit sentence plus its neighbours in the same paragraph: +-w sentences
        (w < 0: the whole paragraph), nearest first, stopping at max_chars."""
        par = self._paragraph(unit)
        pos = next((i for i, u in enumerate(par) if u.unit_id == unit.unit_id), None)
        if pos is None:
            return [unit]
        lo, hi = (0, len(par) - 1) if w < 0 else (max(0, pos - w), min(len(par) - 1, pos + w))
        chosen, size = {pos}, len(unit.text)
        for d in range(1, len(par)):
            for j in (pos - d, pos + d):
                if lo <= j <= hi:
                    if size + len(par[j].text) + 1 > max_chars:
                        return [par[k] for k in sorted(chosen)]
                    chosen.add(j)
                    size += len(par[j].text) + 1
        return [par[k] for k in sorted(chosen)]

    def _widen(self, ranked: list, w: int, rid: str = "") -> list:
        """Ranking unchanged; each SUPPORT sentence's text becomes its neighbour window, so
        binding extraction, the grounding check and the answer call read the window. A SUPPORT
        sentence already inside a higher-ranked window is dropped (it is already shown)."""
        cap = int(getattr(self.config, "support_window_max_chars", 1500))
        out, shown = [], set()
        for c in ranked:
            if c.verification != "SUPPORT":
                continue
            if c.unit.unit_id in shown:
                continue
            win = self._window(c.unit, w, cap)
            ids = [u.unit_id for u in win]
            shown.update(ids)
            self._window_ids.setdefault(rid, {})[c.unit.unit_id] = ids
            unit = dataclasses.replace(c.unit, text=" ".join(u.text for u in win))
            out.append(dataclasses.replace(c, unit=unit))
        out += [dataclasses.replace(c) for c in ranked if c.verification != "SUPPORT"]
        for i, c in enumerate(out):
            c.rank = i + 1
        return out

    def _run_step(self, req, reqs, all_candidates, unit_pool, gap=False):
        candidates = self.retriever.retrieve(req, self.register_mgr.entries)
        ranked = self._rerank(req, candidates)
        entry, ranked = self._add(req, ranked, reqs, gap=gap)
        all_candidates[req.id] = ranked
        for c in ranked:
            unit_pool[c.unit.unit_id] = c.unit
        return entry, ranked

    def _backtrack(self, ordered_reqs, all_candidates, unit_pool) -> None:
        """
        Binding beam by backtracking: a dependent step that is still NOT FOUND
        re-runs once per alternative value of the step it depends on (list items,
        values from that step's next passages). The first alternative under which
        it is supported is kept (and downstream missing steps re-run); otherwise
        the register is restored.
        """
        width = getattr(self.config, "backtrack_width", 3)
        for req in ordered_reqs:
            e = self.register_mgr.get(req.id)
            if (e is not None and e.is_supported) or not req.depends_on:
                continue
            if req.id in getattr(self, "_skipped", {}):
                continue          # halt_on_missing: a skipped step is not searched
            for d in req.depends_on:
                de = self.register_mgr.get(d)
                if not (de and de.is_supported and de.binding):
                    continue
                dreq = next((r for r in ordered_reqs if r.id == d), None)
                if dreq is None:
                    continue
                alts = self.register_mgr.alternative_bindings(
                    dreq, all_candidates.get(d, []), llm_client=self.llm_client,
                    max_calls=getattr(self.config, "backtrack_extract_calls", 3))[:width]
                done = False
                for alt, uid in alts:
                    snap = self.register_mgr.snapshot()
                    saved = all_candidates.get(req.id)
                    self.register_mgr.rebind(d, alt, uid)
                    entry, _ = self._run_step(req, ordered_reqs, all_candidates, unit_pool, gap=True)
                    if entry.is_supported:
                        logger.info("Backtrack: %s %r -> %r made %s found %r",
                                    d, de.binding, alt, req.id, entry.binding)
                        done = True
                        break
                    logger.info("Backtrack: %s -> %r did not help %s", d, alt, req.id)
                    self.register_mgr.restore(snap)
                    if saved is not None:
                        all_candidates[req.id] = saved
                if done and getattr(self.config, "halt_on_missing", False):
                    # sequential: continue with the skipped steps in order, stop again at a miss
                    for later in ordered_reqs[ordered_reqs.index(req) + 1:]:
                        if later.id not in self._skipped:
                            continue
                        self._skipped.pop(later.id)
                        entry2, _ = self._run_step(later, ordered_reqs, all_candidates, unit_pool, gap=True)
                        if not entry2.is_supported:
                            for rest in ordered_reqs[ordered_reqs.index(later) + 1:]:
                                if rest.id in self._skipped:
                                    self._skipped[rest.id] = f"skipped: {later.id} found no answer"
                            break
                    break
                if done:
                    for later in ordered_reqs:
                        le = self.register_mgr.get(later.id)
                        if req.id in later.depends_on and (le is None or not le.is_supported):
                            self._run_step(later, ordered_reqs, all_candidates, unit_pool, gap=True)
                    break

    def _replan_missing(self, question, ordered_reqs, all_candidates, unit_pool) -> int:
        """
        Re-plan on failure: each still-unsupported step whose inputs are known is
        rewritten into 1-2 sub-steps (pipeline/replan.py) and retried; a found
        answer is adopted by the step, and its missing dependants are re-run.
        Returns the LLM calls used (the binding calls are counted elsewhere).
        """
        from registerrag.pipeline.replan import replan_step
        calls, budget = 0, getattr(self.config, "replan_max_per_question", 2)
        for req in ordered_reqs:
            if budget <= 0:
                break
            e = self.register_mgr.get(req.id)
            if e is not None and e.is_supported:
                continue
            if not all((self.register_mgr.get(d) and self.register_mgr.get(d).is_supported)
                       for d in req.depends_on):
                continue
            budget -= 1
            titles = [c.unit.document_title for c in all_candidates.get(req.id, [])][:8]
            subs, n = replan_step(question, req, self.register_mgr.entries, titles, self.config)
            calls += n
            if not subs:
                continue
            reqs = list(ordered_reqs) + subs
            last = None
            for s in subs:
                last, ranked = self._run_step(s, reqs, all_candidates, unit_pool, gap=True)
                if not last.is_supported:
                    break
            found = last is not None and last.is_supported
            if found:
                self.register_mgr.adopt(subs[-1].id, req.id)
                all_candidates[req.id] = all_candidates[subs[-1].id]
                logger.info("Replan %s found %r", req.id, last.binding)
            for s in subs:
                self.register_mgr.drop(s.id)
                all_candidates.pop(s.id, None)
            if found:
                # dependants that were missing get one more pass with the new binding
                for dep in ordered_reqs:
                    de = self.register_mgr.get(dep.id)
                    if req.id in dep.depends_on and (de is None or not de.is_supported):
                        self._run_step(dep, ordered_reqs, all_candidates, unit_pool, gap=True)
        return calls

    def _build_bridge_query(
        self,
        gap_req: Requirement,
        all_requirements: list[Requirement],
    ) -> str:
        """
        Build a targeted bridge query for a gap requirement.

        Strategy: substitute resolved dep bindings directly into the
        information need as noun phrases, then append the binding as an
        anchor term. This gives BM25 a concrete entity to match against.

        Example:
          information_need = "birthplace of the director of Inception"
          R1 binding       = "Christopher Nolan"
          bridge query     = "Christopher Nolan birthplace born nationality country"
        """
        base = gap_req.information_need
        resolved_bindings = []

        for dep_id in gap_req.depends_on:
            dep_entry = self.register_mgr.get(dep_id)
            if dep_entry and dep_entry.is_supported and dep_entry.binding:
                resolved_bindings.append(dep_entry.binding)

        if resolved_bindings:
            # Put bindings first so BM25 anchors on the entity
            binding_str = " ".join(resolved_bindings)
            return f"{binding_str} {base}"

        return base
