"""Run the plan check (registerrag/pipeline/plan_check.py) on the plans a finished run already
made, without any LLM call: which plans would be flagged, by which rule, and how flagged vs
unflagged plans scored. Tells whether the rules catch the bad plans before spending a run.

Usage (from registerrag_clean):
  python experiments\\plan_check\\offline_check.py <run dir> [out.md]
  e.g. runs\\musique100_balanced\\bge_v4_replan
"""
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from registerrag.config import Config                     # noqa: E402
from registerrag.models import Requirement                # noqa: E402
from registerrag.pipeline.plan_check import check_plan, question_names  # noqa: E402

REQ = re.compile(r"^\| (R\d+) \| (.*?) \| (\w+) \| \w+ \| (.*?) \|$", re.M)


def plan_from_trace(md: str) -> list[Requirement]:
    head = md.split("## Retrieval")[0]
    return [Requirement(id=rid, information_need=need.replace("\\|", "|"),
                        depends_on=re.findall(r"R\d+", deps), expected_answer_type=t,
                        criticality="required")
            for rid, need, t, deps in REQ.findall(head)]


def main(run_dir: str, out_path: str | None = None) -> None:
    cfg = Config()
    cfg.plan_check_min_steps = 2
    ev = os.path.join(run_dir, "eval")
    em = {json.loads(l)["id"]: json.loads(l)["em"] for l in open(os.path.join(ev, "score_rows.jsonl"), encoding="utf-8")}
    rows = [json.loads(l) for l in open(os.path.join(ev, "results.jsonl"), encoding="utf-8")]
    lines = ["# Plan check on the plans of " + run_dir, ""]
    stat = Counter()
    by_rule = Counter()
    detail = []
    for r in rows:
        qid = r["question_id"]
        # the first attempt's plan is what the check would see (replan_on_failure runs later)
        md = open(os.path.join(ev, "traces", f"{qid}.md"), encoding="utf-8").read()
        reqs = plan_from_trace(md)
        probs = check_plan(r["question"], reqs, cfg)
        flagged = bool(probs)
        stat[(flagged, int(em[qid]))] += 1
        for rule in {p["rule"] for p in probs}:
            by_rule[(rule, int(em[qid]))] += 1
        if probs:
            detail.append((qid, int(em[qid]), r["question"], question_names(r["question"]),
                           [x.information_need for x in reqs], [p["detail"] for p in probs]))
    n_f = stat[(True, 0)] + stat[(True, 1)]
    n_u = stat[(False, 0)] + stat[(False, 1)]
    lines += [
        "| plans | questions | EM correct | EM |", "|---|---|---|---|",
        f"| flagged | {n_f} | {stat[(True, 1)]} | {stat[(True, 1)] / max(1, n_f):.3f} |",
        f"| not flagged | {n_u} | {stat[(False, 1)]} | {stat[(False, 1)] / max(1, n_u):.3f} |",
        "", "| rule | flagged questions | of them EM correct |", "|---|---|---|"]
    for rule in ("entity", "placeholder", "merged", "connected"):
        t = by_rule[(rule, 0)] + by_rule[(rule, 1)]
        lines.append(f"| {rule} | {t} | {by_rule[(rule, 1)]} |")
    lines += ["", "## Flagged plans", ""]
    for qid, e, q, names, plan, probs in detail:
        lines += [f"### `{qid}` (EM {e})", f"Q: {q}", f"names: {names}", "plan:"]
        lines += [f"  - {p}" for p in plan]
        lines += ["problems:"] + [f"  - {p}" for p in probs] + [""]
    text = "\n".join(lines)
    if out_path:
        open(out_path, "w", encoding="utf-8").write(text)
    print("\n".join(lines[:14]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
