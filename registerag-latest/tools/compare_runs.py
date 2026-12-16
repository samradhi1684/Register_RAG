"""Side-by-side comparison of finished RegisterRAG runs (with cascade/ and abstain/ already computed).

Usage:
  python tools\\compare_runs.py <out_dir> <name>=<run dir> [<name>=<run dir> ...]
  The first run is the baseline for the question-level changes.
  <run dir> holds eval\\ (score.json, summary.json, results.jsonl), cascade\\, abstain\\.

Writes <out_dir>\\comparison.md and comparison.json:
  1. answer quality, overall and per hop (alias-aware EM / F1 from score.json)
  2. pipeline: doc recall, gold passages in top-k retrieved / top-m reranked / generator context,
     strict failure cascade, cost (LLM requests, tokens, latency)
  3. abstention (tools/abstain_eval.py): abstained, answered, answered correct, selective accuracy,
     overall and per hop
  4. question-level changes vs the baseline: EM gained / lost, and how the baseline's answered and
     abstained questions moved (answered correct / answered wrong / abstained)
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

HOPS = ("2hop", "3hop", "4hop")


def _j(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _jl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def load(run_dir: str) -> dict:
    ev = os.path.join(run_dir, "eval")
    cfg = _j(os.path.join(ev, "config.json"))
    return {
        "dir": run_dir,
        "cfg": cfg,
        "score": _j(os.path.join(ev, "score.json")),
        "summary": _j(os.path.join(ev, "summary.json")),
        "cascade": _j(os.path.join(run_dir, "cascade", "cascade_summary.json")),
        "abstain": _j(os.path.join(run_dir, "abstain", "abstain_summary.json")),
        "rows": {r["id"]: r for r in _jl(os.path.join(run_dir, "abstain", "abstain_rows.jsonl"))},
    }


def f3(v):
    return "-" if v is None else f"{v:.3f}"


def outcome(row) -> str:
    if row["abstain"]:
        return "abstained"
    return "answered correct" if row["em"] else "answered wrong"


def main(out_dir: str, specs: list[str]) -> None:
    runs = []
    for s in specs:
        name, path = s.split("=", 1)
        runs.append((name, load(path)))
    os.makedirs(out_dir, exist_ok=True)
    base_name, base = runs[0]
    L = ["# Run comparison", "", f"Baseline for question-level changes: **{base_name}**", "",
         "## Settings", "", "| run | cross-encoder | top-k reranked (top_k_final) | search pool per variant | dir |",
         "|---|---|---|---|---|"]
    for n, r in runs:
        c = r["cfg"]
        L.append(f"| {n} | {c['verifier_model']} | {c['top_k_final']} "
                 f"| {max(c.get('top_k_multi_query', 0), c['top_k_initial'])} | `{r['dir']}` |")

    # 1. answer quality
    L += ["", "## 1. Answer quality (all 100 questions, no abstention)", "",
          "| run | EM | F1 | 2-hop EM | 3-hop EM | 4-hop EM | 2-hop F1 | 3-hop F1 | 4-hop F1 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for n, r in runs:
        o, bt = r["score"]["overall"], r["score"]["by_type"]
        L.append(f"| {n} | {f3(o['em'])} | {f3(o['f1'])} | "
                 + " | ".join(f3(bt.get(h, {}).get("em")) for h in HOPS) + " | "
                 + " | ".join(f3(bt.get(h, {}).get("f1")) for h in HOPS) + " |")

    # 2. pipeline
    L += ["", "## 2. Evidence and cost", "",
          "Gold-passage recall: share of gold passages present at each point (averaged per question). "
          "`in top-m reranked` depends on top-m, so it is not comparable between top-k 10 and 20; "
          "`in context` (what the answer call sees) is.", "",
          "| run | doc recall | gold in retrieved | gold in top-m reranked | gold in context "
          "| units in context | LLM requests / q | tokens / q | latency s / q |",
          "|---|---|---|---|---|---|---|---|---|"]
    for n, r in runs:
        a = r["cascade"]["all"]
        g, mu, cost = a["gold_passage_recall"], a["mean_units"], a["cost"]
        L.append(f"| {n} | {f3(r['summary'].get('doc_recall'))} | {f3(g['retrieved_topk'])} "
                 f"| {f3(g['reranked_topm'])} | {f3(g['context'])} | {mu['context']:.2f} "
                 f"| {cost['llm_requests']:.1f} | {cost['total_tokens']:.0f} | {cost['latency_s']:.1f} |")
    L += ["", "Strict failure cascade (first stage each question fails; rate = of those that passed "
          "the previous stage):", "",
          "| run | retrieval | reranking (top-m) | selection | generation | correct all stages |",
          "|---|---|---|---|---|---|"]
    for n, r in runs:
        c = r["cascade"]["all"]["cascade_4stage"]
        cell = lambda k: f"{c[k]['fail']}/{c[k]['of']} ({c[k]['rate']:.2f})"
        L.append(f"| {n} | {cell('retrieval')} | {cell('reranking')} | {cell('selection')} "
                 f"| {cell('generation')} | {c['correct_all_stages']['n']} |")

    # 2b. strict (answer-sentence) recall, when tools/strict_recall.py has been run
    if all(os.path.exists(os.path.join(r["dir"], "strict", "strict_summary.json")) for _, r in runs):
        L += ["", "## 2b. Evidence per hop: lenient (any sentence of the gold paragraph) vs strict "
              "(the sentence holding the hop's answer)", "",
              "Hop recall = share of gold hops whose evidence is present at that point. "
              "`extraction` = the top sentences answer extraction reads (max(joint_binding_k, "
              "binding_max_candidates)).", "",
              "| run | measure | retrieved | reranked (top-m) | extraction | context | "
              "all hops in context (questions) |", "|---|---|---|---|---|---|---|"]
        for n, r in runs:
            st = _j(os.path.join(r["dir"], "strict", "strict_summary.json"))
            o = st["overall"]
            for mode in ("lenient", "strict"):
                L.append(f"| {n} | {mode} | " + " | ".join(
                    f3(o[f"{mode}_hop_recall_{l}"]) for l in ("retrieved", "reranked", "extraction", "context"))
                    + f" | {f3(o[f'{mode}_all_hops_context'])} |")
        L += ["", "Earlier-hop leak: for steps that depend on an earlier step, how often the step's top "
              "reranked sentence is the sentence an earlier step took its answer from (top-1), and the mean "
              "number of such sentences in its top 5.", "",
              "| run | dependent steps | top-1 leak | top-5 leaks (mean) |", "|---|---|---|---|"]
        for n, r in runs:
            o = _j(os.path.join(r["dir"], "strict", "strict_summary.json"))["overall"]
            if "leak_top1_rate" in o:
                L.append(f"| {n} | {o['dependent_steps']} | {f3(o['leak_top1_rate'])} | {f3(o['leak_top5_mean'])} |")
        L += ["", "Strict hop recall per hop type (reranked / extraction / context):", "",
              "| run | " + " | ".join(HOPS) + " |", "|---|" + "---|" * len(HOPS)]
        for n, r in runs:
            st = _j(os.path.join(r["dir"], "strict", "strict_summary.json"))["by_type"]
            L.append(f"| {n} | " + " | ".join(
                " / ".join(f3(st[h][f"strict_hop_recall_{l}"]) for l in ("reranked", "extraction", "context"))
                if h in st else "-" for h in HOPS) + " |")

    # 3. abstention
    L += ["", "## 3. With abstention (abstain if any step unsupported / refusal / no evidence)", "",
          "| run | type | abstained | answered | answered correct | answered wrong | coverage "
          "| selective acc | effective acc |",
          "|---|---|---|---|---|---|---|---|---|"]
    for n, r in runs:
        groups = [("all", r["abstain"]["overall"])] + [(h, r["abstain"]["by_type"].get(h)) for h in HOPS]
        for t, s in groups:
            if s is None:
                continue
            L.append(f"| {n} | {t} | {s['abstained']} | {s['answered']} | {s['answered_correct']} "
                     f"| {s['answered_wrong']} | {f3(s['coverage'])} | {f3(s['selective_accuracy'])} "
                     f"| {f3(s['effective_accuracy'])} |")

    # 4. question-level changes
    L += ["", f"## 4. Question-level changes vs {base_name}", "",
          "| run | EM gained | EM lost | net | baseline answered: still correct / became wrong / now abstained "
          "| baseline abstained: now answered correct / answered wrong / still abstained |",
          "|---|---|---|---|---|---|"]
    detail = {}
    for n, r in runs[1:]:
        gained = [q for q in base["rows"] if not base["rows"][q]["em"] and r["rows"][q]["em"]]
        lost = [q for q in base["rows"] if base["rows"][q]["em"] and not r["rows"][q]["em"]]
        mv = Counter()
        for q, b in base["rows"].items():
            mv[(outcome(b), outcome(r["rows"][q]))] += 1
        ba = lambda to: mv[("answered correct", to)] + mv[("answered wrong", to)]
        L.append(f"| {n} | {len(gained)} | {len(lost)} | {len(gained) - len(lost):+d} "
                 f"| {mv[('answered correct', 'answered correct')]} correct kept, "
                 f"{mv[('answered correct', 'answered wrong')]} correct->wrong, "
                 f"{mv[('answered wrong', 'answered correct')]} wrong->correct, "
                 f"{ba('abstained')} now abstained "
                 f"| {mv[('abstained', 'answered correct')]} / {mv[('abstained', 'answered wrong')]} "
                 f"/ {mv[('abstained', 'abstained')]} |")
        detail[n] = {"gained": gained, "lost": lost,
                     "transitions": {f"{a} -> {b}": v for (a, b), v in sorted(mv.items())}}
    for n, d in detail.items():
        L += ["", f"### {n}: questions that changed", ""]
        r = dict(runs)[n]
        for label, ids in (("EM gained", d["gained"]), ("EM lost", d["lost"])):
            L.append(f"**{label}** ({len(ids)}):")
            L += [f"- `{q}`: {base['rows'][q]['original_answer']!r} -> {r['rows'][q]['original_answer']!r} "
                  f"(gold {r['rows'][q]['gold_answer']!r}; now {outcome(r['rows'][q])})" for q in ids] or ["- none"]
            L.append("")

    text = "\n".join(L) + "\n"
    with open(os.path.join(out_dir, "comparison.md"), "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(out_dir, "comparison.json"), "w", encoding="utf-8") as f:
        json.dump({"runs": {n: {"dir": r["dir"], "score": r["score"]["overall"],
                                "score_by_type": r["score"]["by_type"],
                                "abstain": r["abstain"], "cascade": r["cascade"]["all"]} for n, r in runs},
                   "changes_vs_baseline": detail}, f, indent=1)
    print(text)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2:])
