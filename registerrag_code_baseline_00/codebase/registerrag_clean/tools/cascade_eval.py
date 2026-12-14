"""Strict-cascade evaluation of a finished RegisterRAG run.

Answer quality (SQuAD-style normalisation: lowercase, strip punctuation / articles / extra spaces;
best gold alias = the one with the highest F1):
  precision = |common tokens| / |predicted tokens|
  recall    = |common tokens| / |gold tokens|
  F1        = 2PR / (P + R), computed per question from that P and R, then averaged
  EM        = normalised prediction == normalised gold (any alias)

Failure cascade. A question passes a stage only if ALL its gold passages pass it. A gold passage
counts as present at a level if at least one of its sentences is there (MuSiQue labels gold at
paragraph level). Each question is assigned to the FIRST stage it fails:
  1. retrieval failure : some gold passage is not in the top-k retrieved candidates
                         (union over all requirement steps of the hybrid BM25+dense pool,
                         k ~ 30 per step: the "Top-N candidates" table + "Pool beyond top-m")
  2. reranking failure : all gold retrieved, but some gold passage is not in the top-m reranked
                         candidates (cross-encoder top-m per step, m = config top_k_final = 10)
  2b. selection failure: all gold in the reranked top-m, but some gold passage is not in the final
                         context given to the generator (RegisterRAG's binding / proof selection).
                         Under the 3-stage norm, where "top-m reranked" = the generator context,
                         this is part of reranking; it is reported both ways.
  3. generation failure: all gold passages in the generator context, EM = 0
Rates are conditioned on the previous stage passing:
  retrieval  = fails / N
  reranking  = fails / (# passed retrieval)
  selection  = fails / (# passed reranking)
  generation = fails / (# passed selection, i.e. all gold in context)
Stages 1-2b are judged on evidence only, so a question can fail a stage yet still have EM = 1
(the answer did not need every gold passage); those are reported as "EM=1 despite".

Usage: python tools/cascade_eval.py <eval_dir> <questions.json> <sentences_flat.jsonl | regex> <out_dir>
Writes <out_dir>/cascade_rows.csv, cascade_summary.json, cascade_report.md
"""
import csv
import json
import re
import string
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from registerrag.data_loaders import load_musique  # noqa: E402

run, data, src, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
cfg = json.loads((run / "config.json").read_text(encoding="utf-8")) if (run / "config.json").exists() else {}
TOP_M = int(cfg.get("top_k_final", cfg.get("config", {}).get("top_k_final", 10)) or 10)

qs, docs = load_musique(data, sentences_file=src) if src != "regex" else load_musique(data)
uid2doc = {}
for d in docs:
    ids = d.get("sentence_ids") or [f"{d['id']}_s{i}" for i in range(len(d["sentences"]))]
    for u in ids:
        uid2doc[u] = d["id"]
GOLD = {q["id"]: list(dict.fromkeys(sf["doc_ids"][0] for sf in q["supporting_facts"])) for q in qs}
RAW = {q["id"]: q for q in json.load(open(data, encoding="utf-8"))}
ALIASES = {i: [q["answer"]] + q.get("answer_aliases", []) for i, q in RAW.items()}


# ── answer metrics ────────────────────────────────────────────────────────────
def normalize(s):
    s = (s or "").lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def prf(pred, gold):
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        same = float(p == g)
        return same, same, same
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0, 0.0, 0.0
    P, R = common / len(p), common / len(g)
    return P, R, 2 * P * R / (P + R)


def answer_scores(pred, aliases):
    best = max((prf(pred, a) + (a,) for a in aliases), key=lambda t: (t[2], t[1]))
    em = float(any(normalize(pred) == normalize(a) for a in aliases))
    return dict(em=em, precision=best[0], recall=best[1], f1=best[2], best_alias=best[3])


# ── trace parsing ─────────────────────────────────────────────────────────────
ROW = re.compile(r"^\|\s*(\d+)\s*\|\s*`([^`]+)`\s*\|", re.M)
POOL = re.compile(r"\*\*Pool beyond top-\d+:\*\*(.*)$", re.M)
UID = re.compile(r"`([^`\s]+)`")


def levels(md):
    retrieved, reranked = set(), set()
    for rank, uid in ROW.findall(md):
        if uid in uid2doc:
            retrieved.add(uid)
            if int(rank) <= TOP_M:
                reranked.add(uid)
    for line in POOL.findall(md):
        retrieved |= {u for u in UID.findall(line) if u in uid2doc}
    return retrieved, reranked


rows = []
for r in map(json.loads, open(run / "results.jsonl", encoding="utf-8")):
    qid = r["question_id"]
    md = (run / "traces" / f"{qid}.md").read_text(encoding="utf-8")
    retrieved, reranked = levels(md)
    context = [u for u in r["answer_unit_ids"] if u in uid2doc]
    gold = GOLD[qid]
    dset = {lvl: {uid2doc[u] for u in units} for lvl, units in
            (("retrieved", retrieved), ("reranked", reranked), ("context", context))}
    rec = {lvl: sum(g in dset[lvl] for g in gold) / len(gold) for lvl in dset}
    a = answer_scores(r["predicted_answer"], ALIASES[qid])
    s1, s2, s2b = rec["retrieved"] == 1, rec["reranked"] == 1, rec["context"] == 1
    if not s1:
        stage = "retrieval"
    elif not s2:
        stage = "reranking"
    elif not s2b:
        stage = "selection"
    elif a["em"] == 0:
        stage = "generation"
    else:
        stage = "correct"
    rows.append(dict(
        qid=qid, hops=int(qid[0]), question=RAW[qid]["question"], gold=" | ".join(ALIASES[qid]),
        prediction=r["predicted_answer"], em=a["em"], precision=round(a["precision"], 4),
        recall=round(a["recall"], 4), f1=round(a["f1"], 4), best_alias=a["best_alias"],
        n_gold=len(gold), recall_retrieved=round(rec["retrieved"], 3), recall_reranked=round(rec["reranked"], 3),
        recall_context=round(rec["context"], 3), n_retrieved=len(retrieved), n_reranked=len(reranked),
        n_context=len(context), stage=stage,
        gold_in_context_not_in_topm=int(s2b and not s2),
        llm_requests=r.get("llm_requests"), total_tokens=r.get("total_tokens"), latency_s=r.get("latency_s")))


def summarize(rs):
    n = len(rs)
    mean = lambda k: round(sum(x[k] for x in rs) / n, 4) if n else None  # noqa: E731
    c = Counter(x["stage"] for x in rs)
    p1 = n - c["retrieval"]
    p2 = p1 - c["reranking"]
    p2b = p2 - c["selection"]
    rate = lambda a, b: round(a / b, 4) if b else None  # noqa: E731
    despite = {s: sum(x["stage"] == s and x["em"] == 1 for x in rs) for s in ("retrieval", "reranking", "selection")}
    return {
        "n": n, "em": mean("em"), "precision": mean("precision"), "recall": mean("recall"), "f1": mean("f1"),
        "cascade_4stage": {
            "retrieval": {"fail": c["retrieval"], "of": n, "rate": rate(c["retrieval"], n), "em1_despite": despite["retrieval"]},
            "reranking": {"fail": c["reranking"], "of": p1, "rate": rate(c["reranking"], p1), "em1_despite": despite["reranking"]},
            "selection": {"fail": c["selection"], "of": p2, "rate": rate(c["selection"], p2), "em1_despite": despite["selection"]},
            "generation": {"fail": c["generation"], "of": p2b, "rate": rate(c["generation"], p2b)},
            "correct_all_stages": {"n": c["correct"], "of": n, "rate": rate(c["correct"], n)},
        },
        "cascade_3stage_norm": {   # top-m reranked := generator context
            "retrieval": {"fail": c["retrieval"], "of": n, "rate": rate(c["retrieval"], n)},
            "reranking": {"fail": c["reranking"] + c["selection"], "of": p1, "rate": rate(c["reranking"] + c["selection"], p1)},
            "generation": {"fail": c["generation"], "of": p2b, "rate": rate(c["generation"], p2b)},
        },
        "gold_passage_recall": {"retrieved_topk": mean("recall_retrieved"), "reranked_topm": mean("recall_reranked"),
                                "context": mean("recall_context")},
        "mean_units": {"retrieved": mean("n_retrieved"), "reranked": mean("n_reranked"), "context": mean("n_context")},
        "gold_in_context_but_not_in_topm": sum(x["gold_in_context_not_in_topm"] for x in rs),
        "cost": {"llm_requests": mean("llm_requests"), "total_tokens": mean("total_tokens"), "latency_s": mean("latency_s")},
    }


summary = {"run": str(run), "top_m": TOP_M, "all": summarize(rows),
           "by_hops": {h: summarize([x for x in rows if x["hops"] == h]) for h in (2, 3, 4)}}
with open(out / "cascade_rows.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
(out / "cascade_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

A = summary["all"]
L = [f"# Cascade evaluation: {run}", "", f"n = {A['n']}, top-m = {TOP_M}", "",
     "| | n | EM | Precision | Recall | F1 (from P,R) |", "|---|---|---|---|---|---|",
     f"| all | {A['n']} | {A['em']:.3f} | {A['precision']:.3f} | {A['recall']:.3f} | {A['f1']:.3f} |"]
for h, s in summary["by_hops"].items():
    if not s["n"]:
        continue
    L.append(f"| {h}-hop | {s['n']} | {s['em']:.3f} | {s['precision']:.3f} | {s['recall']:.3f} | {s['f1']:.3f} |")
L += ["", "| Stage | Failures | Of (passed previous) | Conditional rate | EM=1 despite |", "|---|---|---|---|---|"]
for k, v in A["cascade_4stage"].items():
    if k == "correct_all_stages":
        L.append(f"| correct (all stages) | {v['n']} | {v['of']} | {v['rate']} | |")
    else:
        L.append(f"| {k} | {v['fail']} | {v['of']} | {v['rate']} | {v.get('em1_despite', '')} |")
(out / "cascade_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print(json.dumps(summary["all"], indent=1))
