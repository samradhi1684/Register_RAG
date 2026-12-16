"""Tally of the plan check in a finished run vs the baseline, per question.

Reads <run>/eval/results.jsonl (field plan_check, written when plan_check_enabled) and
score_rows.jsonl (alias-aware EM) of both runs. For questions answered by the replan_on_failure
second attempt, the plan check of that attempt is the one recorded.

Usage (from registerrag_clean):
  python experiments\\plan_check\\plan_check_tally.py <baseline run> <plan-check run> [out.md]
"""
import json
import os
import sys
from collections import Counter


def load(run):
    ev = os.path.join(run, "eval")
    res = {json.loads(l)["question_id"]: json.loads(l) for l in open(os.path.join(ev, "results.jsonl"), encoding="utf-8")}
    em = {json.loads(l)["id"]: json.loads(l)["em"] for l in open(os.path.join(ev, "score_rows.jsonl"), encoding="utf-8")}
    return res, em


def main(base_run, run, out=None):
    bres, bem = load(base_run)
    res, em = load(run)
    groups = Counter()
    gained, lost = [], []
    rule_ct = Counter()
    lines = []
    for qid, r in res.items():
        pc = r.get("plan_check") or {}
        flagged = bool(pc.get("first_problems"))
        used = pc.get("used", "first") if flagged else "passed"
        key = "passed check" if not flagged else ("corrected plan used" if used == "corrected"
                                                  else "flagged, first plan kept")
        for rule in pc.get("rules_failed", []):
            rule_ct[rule] += 1
        b, n = int(bem.get(qid, 0)), int(em.get(qid, 0))
        groups[(key, "n")] += 1
        groups[(key, "base")] += b
        groups[(key, "new")] += n
        if n > b:
            gained.append((qid, key, bres[qid]["predicted_answer"], r["predicted_answer"], r["gold_answer"], pc))
        if n < b:
            lost.append((qid, key, bres[qid]["predicted_answer"], r["predicted_answer"], r["gold_answer"], pc))
    lines += ["| plan | questions | baseline EM correct | plan-check EM correct |", "|---|---|---|---|"]
    for key in ("passed check", "flagged, first plan kept", "corrected plan used"):
        lines.append(f"| {key} | {groups[(key, 'n')]} | {groups[(key, 'base')]} | {groups[(key, 'new')]} |")
    tot_b = sum(groups[(k, 'base')] for k in ("passed check", "flagged, first plan kept", "corrected plan used"))
    tot_n = sum(groups[(k, 'new')] for k in ("passed check", "flagged, first plan kept", "corrected plan used"))
    lines += [f"| **all** | {len(res)} | {tot_b} | {tot_n} |", "",
              "Rules failed (questions, first plan of the attempt recorded): "
              + ", ".join(f"{k} {v}" for k, v in rule_ct.most_common()), ""]
    for title, rows in (("EM gained", gained), ("EM lost", lost)):
        lines += [f"## {title} ({len(rows)})", ""]
        for qid, key, bp, np_, gold, pc in rows:
            lines += [f"### `{qid}` ({key})", f"baseline '{bp}' -> now '{np_}' (gold '{gold}')"]
            if pc.get("first_problems"):
                lines += ["first plan:"] + [f"  - {s}" for s in pc.get("first_plan", [])]
                lines += ["problems:"] + [f"  - {s}" for s in pc["first_problems"]]
                if pc.get("corrected_plan"):
                    lines += ["corrected plan:"] + [f"  - {s}" for s in pc["corrected_plan"]]
            lines += [""]
    text = "\n".join(lines)
    if out:
        open(out, "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
