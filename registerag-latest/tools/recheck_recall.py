"""Recompute RegisterRAG doc recall at two levels and reclassify failures with the same
definitions ChunkRAG/LiveLedger use:
  pool recall : gold paragraphs with >=1 sentence anywhere in the retrieved candidates (all steps)
                -- this is what RegisterRAG's reported doc_recall measures
  ctx recall  : gold paragraphs with >=1 sentence in what the answer LLM actually received
                (answer_unit_ids)
  wrong answers -> retrieval  : not all gold paragraphs in the pool
                   reranking  : all in pool, not all in the LLM context
                   generation : all gold paragraphs in the LLM context, answer still wrong
Usage: python tools/recheck_recall.py <eval_dir> <questions.json> <v3 flat jsonl | regex>
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from registerrag.data_loaders import load_musique  # noqa: E402

run, data, src = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
qs, docs = (load_musique(data, sentences_file=src) if src != "regex" else load_musique(data))
uid2doc, uid2text = {}, {}
for d in docs:
    ids = d.get("sentence_ids") or [f"{d['id']}_s{i}" for i in range(len(d["sentences"]))]
    for u, t in zip(ids, d["sentences"]):
        uid2doc[u], uid2text[u] = d["id"], t
gold = {q["id"]: [sf["doc_ids"][0] for sf in q["supporting_facts"]] for q in qs}
answers = {q["id"]: [q["answer"]] + q["answer_aliases"] for q in qs}
res = {r["question_id"]: r for r in map(json.loads, open(run / "results.jsonl", encoding="utf-8"))}
em = {r["id"]: r["em"] for r in map(json.loads, open(run / "score_rows.jsonl", encoding="utf-8"))}


def norm(s):
    return " ".join(re.sub(r"[^\w\s]", " ", s.lower()).split())


rows, cls = [], Counter()
for qid, r in res.items():
    md = (run / "traces" / f"{qid}.md").read_text(encoding="utf-8")
    pool = set(re.findall(r"`([^`\s]+__p\d+__s\d+|[^`\s]+_s\d+)`", md)) & set(uid2doc)
    ctx = [u for u in r["answer_unit_ids"] if u in uid2doc]
    g = gold[qid]
    pool_docs, ctx_docs = {uid2doc[u] for u in pool}, {uid2doc[u] for u in ctx}
    pr = sum(d in pool_docs for d in g) / len(g)
    cr = sum(d in ctx_docs for d in g) / len(g)
    ans_in_ctx = any(norm(a) and norm(a) in norm(uid2text[u]) for a in answers[qid] for u in ctx)
    if em[qid] == 1:
        c = "correct"
    elif pr < 1:
        c = "retrieval"
    elif cr < 1:
        c = "reranking"
    else:
        c = "generation"
    cls[c] += 1
    rows.append({"qid": qid, "reported_doc_recall": r["doc_recall"], "pool_recall": round(pr, 3),
                 "ctx_recall": round(cr, 3), "ctx_units": len(ctx), "answer_string_in_ctx": ans_in_ctx,
                 "reported_failure": r["failure_type"], "unified_failure": c})

n = len(rows)
mean = lambda k: round(sum(x[k] for x in rows) / n, 3)  # noqa: E731
print(json.dumps({
    "reported_doc_recall": mean("reported_doc_recall"), "pool_recall_recomputed": mean("pool_recall"),
    "ctx_doc_recall": mean("ctx_recall"),
    "ctx_all_gold_rate": round(sum(x["ctx_recall"] == 1 for x in rows) / n, 3),
    "mean_ctx_units": mean("ctx_units"),
    "answer_string_in_ctx_rate": round(sum(x["answer_string_in_ctx"] for x in rows) / n, 3),
    "unified_failures": dict(cls),
    "reported_failures": dict(Counter(x["reported_failure"] for x in rows)),
}, indent=1))
(run.parent / "recall_recheck.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
