"""Hop-count analysis for experiments/hop_count.

For each run: the planner's number of requirements vs the gold hop count (len of MuSiQue
question_decomposition), the hop target it was given (hop_count_mode), and EM split by whether
the planner's count was right. Writes results/hop_eval.md and results/hop_eval.json.

  python experiments\\hop_count\\hop_eval.py   (from registerrag_clean)
"""
import json
import os
from collections import Counter, defaultdict

E = "experiments/hop_count"
RUNS = ["00_baseline", "01_predicted_hops", "02_oracle_hops"]
gold = json.load(open(f"{E}/gold_hops.json", encoding="utf-8"))


def load(n):
    rows = [json.loads(l) for l in open(f"{E}/runs/{n}/eval/results.jsonl", encoding="utf-8") if l.strip()]
    em = {}
    p = f"{E}/runs/{n}/abstain/abstain_rows.jsonl"
    for l in open(p, encoding="utf-8"):
        r = json.loads(l)
        em[r["id"]] = r["em"]          # alias-aware EM (score_rows)
    return rows, em


def pct(a, b):
    return f"{a}/{b} ({a / b:.2f})" if b else "-"


def confusion(pairs, title, col):
    L = [f"**{title}** (rows: gold hops, columns: {col})", "",
         "| gold \\ " + col + " | " + " | ".join(str(k) for k in range(1, 7)) + " |",
         "|---|" + "---|" * 6]
    c = Counter(pairs)
    for g in (2, 3, 4):
        L.append(f"| {g} | " + " | ".join(str(c.get((g, k), "")) for k in range(1, 7)) + " |")
    return L + [""]


out, L = {}, ["# Hop count: prediction, planner count and answers", ""]
for n in RUNS:
    rows, em = load(n)
    d = {"run": n}
    by = defaultdict(list)
    for r in rows:
        by[gold[r["question_id"]]].append(r)
    plan_ok = [r for r in rows if r["requirements_count"] == gold[r["question_id"]]]
    plan_bad = [r for r in rows if r["requirements_count"] != gold[r["question_id"]]]
    d["planner_count_correct"] = len(plan_ok)
    d["planner_count_correct_by_hops"] = {g: sum(r["requirements_count"] == g for r in v) for g, v in sorted(by.items())}
    d["em"] = sum(em[r["question_id"]] for r in rows) / len(rows)
    d["em_when_count_correct"] = sum(em[r["question_id"]] for r in plan_ok) / len(plan_ok) if plan_ok else None
    d["em_when_count_wrong"] = sum(em[r["question_id"]] for r in plan_bad) / len(plan_bad) if plan_bad else None
    d["planner_under"] = sum(r["requirements_count"] < gold[r["question_id"]] for r in rows)
    d["planner_over"] = sum(r["requirements_count"] > gold[r["question_id"]] for r in rows)
    tgt = [r for r in rows if r.get("hop_target")]
    if tgt:
        d["target_correct"] = sum(r["hop_target"] == gold[r["question_id"]] for r in tgt)
        d["target_correct_by_hops"] = {g: sum(r.get("hop_target") == g for r in v) for g, v in sorted(by.items())}
        d["planner_followed_target"] = sum(r["requirements_count"] == r["hop_target"] for r in tgt)
        d["targets_given"] = len(tgt)
    out[n] = d

    L += [f"## {n}", "",
          f"- EM (alias-aware): {d['em']:.3f}",
          f"- planner's number of steps = gold hops: {pct(d['planner_count_correct'], len(rows))}; "
          f"too few {d['planner_under']}, too many {d['planner_over']}",
          "- by gold hops: " + ", ".join(f"{g}-hop {pct(k, len(by[g]))}" for g, k in d["planner_count_correct_by_hops"].items()),
          f"- EM when the planner's count is right: {d['em_when_count_correct'] or 0:.3f} "
          f"({len(plan_ok)} q); when wrong: {d['em_when_count_wrong'] or 0:.3f} ({len(plan_bad)} q)"]
    if tgt:
        L += [f"- hop target = gold hops: {pct(d['target_correct'], d['targets_given'])} "
              "(" + ", ".join(f"{g}-hop {pct(k, len(by[g]))}" for g, k in d["target_correct_by_hops"].items()) + ")",
              f"- planner returned exactly the target: {pct(d['planner_followed_target'], d['targets_given'])}"]
    L.append("")
    if tgt and n != "02_oracle_hops":
        L += confusion([(gold[r["question_id"]], r["hop_target"]) for r in tgt], "Predicted hops", "predicted")
    L += confusion([(gold[r["question_id"]], r["requirements_count"]) for r in rows], "Planner steps", "steps")

os.makedirs(f"{E}/results", exist_ok=True)
open(f"{E}/results/hop_eval.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
json.dump(out, open(f"{E}/results/hop_eval.json", "w", encoding="utf-8"), indent=1)
print("\n".join(L))
