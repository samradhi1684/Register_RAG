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
        lines.append("")

        if candidates:
            lines += [
                f"**Top-{len(candidates)} candidates:**",
                "",
                "| Rank | Unit ID | Hybrid | Rerank | Text (truncated) | Verification |",
                "|------|---------|--------|--------|------------------|--------------|",
            ]
            for c in candidates[:10]:
                verif_icon = "✓ **SUPPORT**" if c.verification == "SUPPORT" else "NEUTRAL"
                lines.append(
                    f"| {c.rank} | `{c.unit.unit_id}` "
                    f"| {c.hybrid_score:.3f} | {c.rerank_score:.3f} "
                    f"| {_escape(c.unit.text_truncated)} | {verif_icon} |"
                )
            lines.append("")
            if len(candidates) > 10:   # rest of the retrieved pool (for failure analysis)
                lines.append("**Pool beyond top-10:** "
                             + " ".join(f"`{c.unit.unit_id}`" for c in candidates[10:]))
                lines.append("")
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

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return path


def _escape(text: str) -> str:
    """Minimal Markdown table escaping."""
    return text.replace("|", "\\|").replace("\n", " ")
