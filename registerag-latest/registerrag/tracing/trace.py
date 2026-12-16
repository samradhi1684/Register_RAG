"""
Per-question Markdown trace writer.

Each question gets its own .md file at:
  {runs_dir}/traces/{question_id}.md

Format
------
# Question
## Requirements table
## Retrieval & Verification (per requirement)
   - search query
   - top-k candidates with scores
   - binding + confidence
## Working Register
## Proof Certificate
## Final Answer + evaluation
"""
from __future__ import annotations
import datetime
import os
from typing import Optional

from registerrag.models import (
    EvidenceUnit, ProofCertificate, RegisterEntry,
    Requirement, RetrievedCandidate,
)


def write_trace(
    runs_dir: str,
    question_id: str,
    question: str,
    gold_answer: str,
    predicted_answer: str,
    requirements: list[Requirement],
    all_candidates: dict[str, list[RetrievedCandidate]],  # req_id → candidates
    register: dict[str, RegisterEntry],
    proof: ProofCertificate,
    em: float,
    f1: float,
    doc_recall: float,
    failure_type: str,
    latency_s: float,
    llm_calls: int,
    rerank_queries: dict | None = None,   # req_id → cross-encoder query actually used (last call)
    windows: dict | None = None,          # step id → {hit unit id → unit ids shown with it}
    fallback: dict | None = None,         # step id → neighbour-fallback outcome
    plan_check: dict | None = None,       # plan_check_enabled: see pipeline/plan_check.fix_plan
    skipped: dict | None = None,          # halt_on_missing: step id -> why it was not searched
    retrieval_lists: dict | None = None,  # retrieval_fusion: FusionRetriever.last_lists
    gold_docs: set | None = None,         # gold paragraph ids (marks ★ in the ranking-stage lists)
) -> str:
    """Write trace to disk and return the file path."""
    trace_dir = os.path.join(runs_dir, "traces")
    os.makedirs(trace_dir, exist_ok=True)
    path = os.path.join(trace_dir, f"{question_id}.md")

    lines: list[str] = []

    # ── Header ────────────────────────────────────────────────────────────────
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines += [
        f"# Question: {question}",
        "",
        f"**Question ID:** `{question_id}`  |  **Timestamp:** {ts}",
        f"**LLM calls:** {llm_calls}  |  **Latency:** {latency_s:.2f}s",
        "",
        "---",
        "",
    ]

    # ── Requirements ──────────────────────────────────────────────────────────
    lines += [
        "## Requirements",
        "",
        "| ID | Information Need | Type | Criticality | Depends On |",
        "|----|-----------------|------|-------------|------------|",
    ]
    for req in requirements:
        deps = ", ".join(req.depends_on) if req.depends_on else "—"
        lines.append(
            f"| {req.id} | {_escape(req.information_need)} "
            f"| {req.expected_answer_type} | {req.criticality} | {deps} |"
        )
    lines += ["", "---", ""]

    # ── Plan check (plan_check_enabled) ───────────────────────────────────────
    if plan_check:
        lines += ["## Plan Check", ""]
        if not plan_check.get("first_problems"):
            lines += ["The planner's plan passed every rule.", ""]
        else:
            lines += ["**Planner's first plan:**", ""]
            lines += [f"- {_escape(s)}" for s in plan_check.get("first_plan", [])]
            lines += ["", "**Problems found:**", ""]
            lines += [f"- {_escape(p)}" for p in plan_check["first_problems"]]
            lines += ["", f"**Rounds asked:** {plan_check.get('rounds', 0)}  |  "
                          f"**Plan used:** {plan_check.get('used', 'first')}", ""]
            if plan_check.get("final_problems"):
                lines += ["**Problems left in the plan used:**", ""]
                lines += [f"- {_escape(p)}" for p in plan_check["final_problems"]]
                lines += [""]
        lines += ["---", ""]

    # ── Retrieval & Verification ───────────────────────────────────────────────
    lines += ["## Retrieval & Verification", ""]

    for req in requirements:
        candidates = all_candidates.get(req.id, [])
        entry = register.get(req.id)

        lines += [
            f"### {req.id}: {req.information_need}",
            "",
        ]

        # Reconstruct the search query (dependency enrichment)
        query_parts = [req.information_need]
        for dep_id in req.depends_on:
            dep_entry = register.get(dep_id)
            if dep_entry and dep_entry.is_supported and dep_entry.binding:
                query_parts.append(dep_entry.binding)
        query_str = " ".join(query_parts)
        lines.append(f"**Search query:** `{query_str}`")
        if rerank_queries and req.id in rerank_queries:
            lines.append("")
            lines.append(f"**Rerank query:** `{rerank_queries[req.id]}`")
        lines.append("")

        if candidates:
            lines += [
                f"**Top-{len(candidates)} candidates:**",
                "",
                "| Rank | Unit ID | Hybrid | Rerank | Text (truncated) | Verification |",
                "|------|---------|--------|--------|------------------|--------------|",
            ]
            # show every SUPPORT-labelled (top_k_final) candidate, at least 10
            shown = max(10, sum(1 for c in candidates if c.verification == "SUPPORT"))
            for c in candidates[:shown]:
                verif_icon = "✓ **SUPPORT**" if c.verification == "SUPPORT" else "NEUTRAL"
                lines.append(
                    f"| {c.rank} | `{c.unit.unit_id}` "
                    f"| {c.hybrid_score:.3f} | {c.rerank_score:.3f} "
                    f"| {_escape(c.unit.text_truncated)} | {verif_icon} |"
                )
            lines.append("")
            if fallback and req.id in fallback:
                lines += [f"**Neighbour fallback:** {_escape(fallback[req.id])}", ""]
            step_win = (windows or {}).get(req.id) or {}
            if step_win:
                wl = [f"`{c.unit.unit_id}`: " + " ".join(f"`{u}`" for u in step_win[c.unit.unit_id])
                      for c in candidates if c.verification == "SUPPORT" and c.unit.unit_id in step_win]
                if wl:
                    lines += ["**Shown with neighbours:** " + "; ".join(wl), ""]
            if len(candidates) > shown:   # rest of the retrieved pool (for failure analysis)
                lines.append(f"**Pool beyond top-{shown}:** "
                             + " ".join(f"`{c.unit.unit_id}`" for c in candidates[shown:]))
                lines.append("")
        elif skipped and req.id in skipped:
            lines += [f"*Not searched — {skipped[req.id]} (halt_on_missing).*", ""]
        else:
            lines += ["*No candidates retrieved.*", ""]

        if entry and entry.is_supported:
            lines += [
                f"**Binding extracted:** `{entry.binding}`  ",
                f"**Supporting units:** {', '.join(f'`{uid}`' for uid in entry.supporting_unit_ids)}  ",
                f"**Confidence:** {entry.confidence:.2f}",
                "",
            ]
        else:
            lines += ["**Status:** ⚠ MISSING — no SUPPORT evidence found", ""]

    lines += ["---", ""]

    # ── Working Register ───────────────────────────────────────────────────────
    lines += [
        "## Working Register",
        "",
        "| Req | Binding | Status | Confidence | Evidence IDs | Token Cost |",
        "|-----|---------|--------|------------|--------------|------------|",
    ]
    total_tokens = sum(e.token_cost for e in register.values())
    for req in requirements:
        entry = register.get(req.id)
        if entry is None:
            lines.append(f"| {req.id} | — | MISSING | — | — | — |")
            continue
        status_icon = "✓ Supported" if entry.is_supported else "⚠ Missing"
        unit_ids_str = ", ".join(f"`{uid}`" for uid in entry.supporting_unit_ids) or "—"
        lines.append(
            f"| {req.id} | {_escape(entry.binding) or '—'} | {status_icon} "
            f"| {entry.confidence:.2f} | {unit_ids_str} | {entry.token_cost} |"
        )

    from registerrag.config import Config
    lines += [
        "",
        f"**Token budget used:** {total_tokens} / (see config.register_token_budget)",
        "",
        "---",
        "",
    ]

    # ── Proof Certificate ──────────────────────────────────────────────────────
    lines += ["## Proof Certificate", ""]

    if proof.units:
        lines += ["**Minimum sufficient evidence:**", ""]
        for unit in proof.units:
            covered = [rid for rid in proof.covered_requirements
                       if unit.unit_id in (register.get(rid) or RegisterEntry(
                           rid, "", "missing", 0.0, [])).supporting_unit_ids]
            covers_str = ", ".join(covered) if covered else "?"
            lines += [
                f"**`{unit.unit_id}`** (Document: *{unit.document_title}*)",
                f"> \"{unit.text}\"",
                f"Covers: {covers_str}",
                "",
            ]
    else:
        lines += ["*No proof units available.*", ""]

    if proof.dropped_unit_ids:
        dropped_str = ", ".join(f"`{uid}`" for uid in proof.dropped_unit_ids[:10])
        lines += [f"**Dropped as redundant:** {dropped_str}", ""]

    lines += ["---", ""]

    # ── Final Answer ───────────────────────────────────────────────────────────
    em_icon = "✓" if em == 1.0 else "✗"
    failure_label = {
        "none": "✓ Correct",
        "retrieval": "✗ Retrieval failure (evidence not found)",
        "generation": "✗ Generation failure (evidence found, wrong answer)",
        "partial_retrieval": "⚠ Partial retrieval failure",
        "evidence_selection": "✗ Evidence-selection failure (gold retrieved, not in proof)",
    }.get(failure_type, failure_type)

    lines += [
        "## Final Answer",
        "",
        f"**Generated:** {predicted_answer}",
        f"**Gold:** {gold_answer}",
        "",
        f"**EM:** {em_icon} {int(em)}  |  **F1:** {f1:.3f}  |  **Doc Recall:** {doc_recall:.3f}",
        "",
        f"**Failure type:** {failure_label}",
        "",
    ]

    if retrieval_lists:
        lines += _ranking_stages(requirements, all_candidates, retrieval_lists, gold_docs or set())

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return path


def _ranking_stages(requirements, all_candidates, retrieval_lists, gold_docs) -> list[str]:
    """
    Per step: the top of every first-stage list (BM25 / dense or hybrid per query, prior lists),
    the RRF-fused list, and the cross-encoder's final order. Rows are written as "1." so the
    trace parsers (which read "| 1 | `uid` |" rows of the Retrieval section) ignore them.
    ★ = sentence from one of the question's gold paragraphs (any hop).
    """
    out = ["---", "", "## Ranking Stages", "",
           "★ = sentence from one of the question's gold paragraphs (any hop). "
           "Best ★ rank = rank of the first ★ sentence in that list (– = none in the list).", ""]
    for req in requirements:
        rl = retrieval_lists.get(req.id)
        if not rl:
            continue
        doc_of = rl.get("doc_of", {})
        is_gold = lambda uid: doc_of.get(uid) in gold_docs
        star = lambda uid: "★" if is_gold(uid) else ""
        best = lambda uids: next((str(r) for r, u in enumerate(uids, 1) if is_gold(u)), "–")
        cands = all_candidates.get(req.id, [])
        mode = {"rrf": "Way A: BM25 and dense as separate lists, one RRF",
                "score": f"Way B: per-query hybrid λ={rl.get('lambda')}·minmax(dense) + "
                         f"(1-λ)·minmax(BM25), one RRF"}.get(rl["mode"], rl["mode"])
        out += [f"#### {req.id}: {req.information_need}", "",
                f"- Fusion: {mode}; list depth {rl['depth']}, RRF k={int(rl['rrf_k'])}",
                f"- Union of all lists: {rl['union']} sentences; sent to the cross-encoder: {rl['pool']}"
                + (f" (cut at {rl['pool_k']})" if rl['pool_k'] else " (no cut)"),
                "- Queries: " + " | ".join(f"Q{i} `{_escape(q)}`" for i, q in enumerate(rl["queries"], 1)),
                ""]
        ce = [c.unit.unit_id for c in cands]
        fused_all = sorted(rl["fused_rank"], key=rl["fused_rank"].get)
        summary = [f"{name.split(' (')[0]}: {best(full)}" for name, _top, _n, full in rl["lists"]]
        summary += [f"RRF: {best(fused_all)}", f"cross-encoder: {best(ce)}"]
        out += ["- Best ★ rank — " + " · ".join(summary), ""]
        for name, top, n, _full in rl["lists"]:
            out += [f"**{_escape(name)}** — top {len(top)} of {n}", "",
                    "| # | Unit ID | Score | ★ | Text |", "|---|---------|-------|---|------|"]
            for r, (uid, sc, t) in enumerate(top, 1):
                out.append(f"| {r}. | `{uid}` | {sc:.3f} | {star(uid)} | {_escape(t[:110])} |")
            out.append("")
        out += ["**RRF fused** — top 10 (score = Σ 1/(k+rank); from = list#rank)", "",
                "| # | Unit ID | RRF | ★ | From | Text |", "|---|---------|-----|---|------|------|"]
        for r, (uid, sc, src, t) in enumerate(rl["fused"], 1):
            out.append(f"| {r}. | `{uid}` | {sc:.4f} | {star(uid)} | {', '.join(src)} "
                       f"| {_escape(t[:90])} |")
        out += ["", "**Cross-encoder final** — top 10", "",
                "| # | Unit ID | CE score | RRF rank | ★ | Label | Text |",
                "|---|---------|----------|----------|---|-------|------|"]
        for c in cands[:10]:
            uid = c.unit.unit_id
            out.append(f"| {c.rank}. | `{uid}` | {c.rerank_score:.3f} | {rl['fused_rank'].get(uid, '–')} "
                       f"| {star(uid)} | {c.verification} | {_escape(c.unit.text[:90])} |")
        out.append("")
    return out


def _escape(text: str) -> str:
    """Minimal Markdown table escaping."""
    return text.replace("|", "\\|").replace("\n", " ")
