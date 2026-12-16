"""Abstention evaluation of a finished RegisterRAG run.

The pipeline is left exactly as it is (same planner, retrieval, binding, backtracking, replan on
failure, generation). Abstention is applied to the FINAL state of each question, i.e. the attempt
the pipeline kept after replan on failure, so running it here on results.jsonl gives the same
outcome as abstaining inside the pipeline would.

Abstain rule: the system answers "ABSTAIN" instead of its predicted answer when ANY of:
  unsupported  : supported_requirements < requirements_count (some step found no valid binding)
  no_plan      : requirements_count == 0 (the planner produced no steps)
  refusal      : the predicted answer is a refusal / "not found" (same _REFUSAL pattern the
                 pipeline uses in pipeline/generator.py)
  no_evidence  : the proof certificate is empty (proof_units_count == 0)
A question can hit several reasons; it is abstained if it hits at least one.

Correctness: EM from score_rows.jsonl (alias-aware scorer, the same as score.json) when present,
otherwise EM from results.jsonl. F1 likewise.

Reported (overall and per hop type):
  total, abstained, answered, answered correct, answered wrong
  coverage            = answered / total
  selective accuracy  = answered correct / answered        (precision of the answers given)
  original accuracy   = correct / total without abstention
  effective accuracy  = answered correct / total            (abstain counted as not correct)
  wrong avoided       = abstained questions whose original answer was wrong
  correct lost        = abstained questions whose original answer was correct

Usage:
  python tools\\abstain_eval.py <run eval dir> [out dir]
  e.g. python tools\\abstain_eval.py runs\\musique100_balanced\\bge_v4_replan\\eval
Writes to <out dir> (default <run eval dir>\\..\\abstain):
  abstain_rows.jsonl     one row per question with the decision and reasons
  results_abstain.jsonl  results.jsonl with predicted_answer = "ABSTAIN" where abstained
  abstain_summary.json   the numbers above
  abstain_report.md      the same as tables
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from registerrag.pipeline.generator import _REFUSAL  # noqa: E402

ABSTAIN = "ABSTAIN"
REASONS = ("unsupported", "no_plan", "refusal", "no_evidence")


def abstain_reasons(r: dict) -> list[str]:
    """Reasons to abstain on one results.jsonl row ([] = answer)."""
    out = []
    n_req = r.get("requirements_count", 0) or 0
    if n_req == 0:
        out.append("no_plan")
    elif ((r.get("supported_requirements", 0) or 0) < n_req
          and not (r.get("parent_fallback") or {}).get("used")):
        out.append("unsupported")
    if _REFUSAL.search(r.get("predicted_answer") or ""):
        out.append("refusal")
    if (r.get("proof_units_count", 0) or 0) == 0:
        out.append("no_evidence")
    return out


def hop_type(qid: str) -> str:
    m = re.match(r"(\d+)hop", qid)
    return f"{m.group(1)}hop" if m else "other"


def _read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _stats(rows: list[dict]) -> dict:
    n = len(rows)
    ab = [x for x in rows if x["abstain"]]
    ans = [x for x in rows if not x["abstain"]]
    ans_ok = sum(x["em"] for x in ans)
    orig_ok = sum(x["em"] for x in rows)
    reasons = Counter(rr for x in ab for rr in x["reasons"])

    def div(a, b):
        return round(a / b, 4) if b else None

    return {
        "total": n,
        "abstained": len(ab),
        "answered": len(ans),
        "answered_correct": int(ans_ok),
        "answered_wrong": len(ans) - int(ans_ok),
        "coverage": div(len(ans), n),
        "selective_accuracy": div(ans_ok, len(ans)),
        "selective_f1": div(sum(x["f1"] for x in ans), len(ans)),
        "original_accuracy": div(orig_ok, n),
        "original_f1": div(sum(x["f1"] for x in rows), n),
        "effective_accuracy": div(ans_ok, n),
        "original_wrong": n - int(orig_ok),
        "wrong_avoided": sum(1 for x in ab if not x["em"]),
        "correct_lost": int(sum(x["em"] for x in ab)),
        "abstain_reasons": {k: reasons.get(k, 0) for k in REASONS},
    }


def main(eval_dir: str, out_dir: str | None = None) -> dict:
    out_dir = out_dir or os.path.join(os.path.dirname(os.path.normpath(eval_dir)), "abstain")
    os.makedirs(out_dir, exist_ok=True)
    results = _read_jsonl(os.path.join(eval_dir, "results.jsonl"))
    score_path = os.path.join(eval_dir, "score_rows.jsonl")
    scored = {s["id"]: s for s in _read_jsonl(score_path)} if os.path.exists(score_path) else {}
    em_source = "score_rows.jsonl (alias-aware)" if scored else "results.jsonl"

    rows, abstained_results = [], []
    for r in results:
        qid = r["question_id"]
        s = scored.get(qid, {})
        reasons = abstain_reasons(r)
        row = {
            "id": qid,
            "type": s.get("type") or hop_type(qid),
            "question": r.get("question"),
            "gold_answer": r.get("gold_answer"),
            "original_answer": r.get("predicted_answer"),
            "final_answer": ABSTAIN if reasons else r.get("predicted_answer"),
            "abstain": bool(reasons),
            "reasons": reasons,
            "requirements": r.get("requirements_count"),
            "supported": r.get("supported_requirements"),
            "proof_units": r.get("proof_units_count"),
            "em": float(s.get("em", r.get("em", 0.0)) or 0.0),
            "f1": float(s.get("f1", r.get("f1", 0.0)) or 0.0),
        }
        rows.append(row)
        ar = dict(r)
        if reasons:
            ar.update(predicted_answer=ABSTAIN, em=0.0, f1=0.0, abstained=True, abstain_reasons=reasons)
        else:
            ar["abstained"] = False
        abstained_results.append(ar)

    by_type = defaultdict(list)
    for x in rows:
        by_type[x["type"]].append(x)
    summary = {
        "eval_dir": eval_dir,
        "em_source": em_source,
        "rule": "abstain if any requirement unsupported, no plan, refusal answer, or empty proof",
        "overall": _stats(rows),
        "by_type": {t: _stats(by_type[t]) for t in sorted(by_type)},
    }

    with open(os.path.join(out_dir, "abstain_rows.jsonl"), "w", encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "results_abstain.jsonl"), "w", encoding="utf-8") as f:
        for x in abstained_results:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "abstain_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    report = _report(summary, rows)
    with open(os.path.join(out_dir, "abstain_report.md"), "w", encoding="utf-8") as f:
        f.write(report)
    print(report)
    print(f"written to {out_dir}")
    return summary


def _pct(v):
    return "-" if v is None else f"{v:.3f}"


def _report(summary: dict, rows: list[dict]) -> str:
    groups = [("OVERALL", summary["overall"])] + list(summary["by_type"].items())
    L = [
        "# Abstention evaluation",
        "",
        f"Run: `{summary['eval_dir']}`  ",
        f"Rule: {summary['rule']}  ",
        f"Correctness: EM from {summary['em_source']}",
        "",
        "| type | total | abstained | answered | answered correct | answered wrong "
        "| coverage | selective acc | selective F1 | original acc | effective acc "
        "| wrong avoided | correct lost |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in groups:
        L.append(
            f"| {name} | {s['total']} | {s['abstained']} | {s['answered']} | {s['answered_correct']} "
            f"| {s['answered_wrong']} | {_pct(s['coverage'])} | {_pct(s['selective_accuracy'])} "
            f"| {_pct(s['selective_f1'])} | {_pct(s['original_accuracy'])} "
            f"| {_pct(s['effective_accuracy'])} | {s['wrong_avoided']} | {s['correct_lost']} |")
    L += ["", "Abstain reasons (a question can have several):", "",
          "| type | " + " | ".join(REASONS) + " |", "|---|" + "---|" * len(REASONS)]
    for name, s in groups:
        L.append(f"| {name} | " + " | ".join(str(s["abstain_reasons"][k]) for k in REASONS) + " |")
    L += ["", "Correct answers lost to abstention:", ""]
    lost = [x for x in rows if x["abstain"] and x["em"]]
    L += [f"- `{x['id']}` answer {x['original_answer']!r} (gold {x['gold_answer']!r}); "
          f"reasons: {', '.join(x['reasons'])}; supported {x['supported']}/{x['requirements']}"
          for x in lost] or ["- none"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
