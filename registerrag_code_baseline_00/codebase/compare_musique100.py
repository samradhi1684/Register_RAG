"""MuSiQue-100: ChunkRAG vs LiveLedger vs RegisterRAG (MiniLM best, bge-small best).
Writes musique100_system_comparison.csv (per question) + musique100_system_comparison_summary.csv.

Token accounting
  total tokens : everything the system pushes through a model (LLM + cross-encoder reranker).
                 Chunk/LiveLedger: their own `total_tokens_processed` (tiktoken cl100k).
                 RegisterRAG logs LLM tokens only, so reranker tokens are ESTIMATED here:
                 sum over unique candidate units in the trace of tiktoken(question + unit) --
                 a lower bound (a unit reranked for several requirements is counted once).
  LLM tokens   : prompt + completion tokens sent to/returned by qwen2.5:7b.
                 RegisterRAG: exact (Ollama counts).  ChunkRAG: exact (1 call = peak prompt +
                 tiktoken(prediction)).  LiveLedger: per-call prompts are not logged, so this is
                 an UPPER BOUND = LLM calls x peak prompt + 64 completion tokens per call.
"""
import csv
import json
import re
import statistics as st
from pathlib import Path

import tiktoken

ROOT = Path(__file__).resolve().parent
ENC = tiktoken.get_encoding("cl100k_base")
tok = lambda s: len(ENC.encode(s))  # noqa: E731
Q = json.load(open(ROOT / "musique_100_sample.json", encoding="utf-8"))
QIDS = [q["id"] for q in Q]
QTEXT = {q["id"]: q["question"] for q in Q}
HOPS = {q["id"]: int(q["id"][0]) for q in Q}
Q30 = {q["id"] for q in json.load(open(ROOT / "musique_30_sample.json", encoding="utf-8"))}
UTEXT = {}
for line in open(ROOT / "musique_100_sentences_v3_flat.jsonl", encoding="utf-8"):
    r = json.loads(line)
    UTEXT[r["sentence_id"]] = r["text"]


def load_baseline(name, d):
    rows = {}
    for r in map(json.loads, open(ROOT / "runs_musique100" / d / "results.jsonl", encoding="utf-8")):
        c = r["calls"]
        llm_calls = c["generator"] + c["compiler"]
        if name == "chunk":
            llm_tok = r["peak_prompt_tokens"] + tok(r["prediction"] or "")
        else:
            llm_tok = llm_calls * r["peak_prompt_tokens"] + 64 * llm_calls
        rt = r["retrieval"]
        rows[r["qid"]] = dict(
            pred=r["prediction"], em=r["em"], f1=r["f1"], llm_calls=llm_calls,
            total_tokens=r["total_tokens_processed"], llm_tokens=llm_tok,
            latency=r["latency_s"], pool_recall=rt["doc_recall@20"], ctx_recall=rt["ctx_doc_recall"],
            ctx_all_gold=int(rt["ctx_all_gold"]), units=len(r["selected"]),
            ctx_tokens=sum(tok(s["text"]) for s in r["selected"]),
            failure={"CORRECT": "correct", "RETRIEVAL_FAILURE": "retrieval", "RERANKING_FAILURE": "reranking",
                     "GENERATION_FAILURE": "generation"}.get(r["failure_category"], r["failure_category"]),
            unit_type="chunk (256w)" if name == "chunk" else "sentence")
    return rows


def load_rr(run):
    base = ROOT / "registerrag_clean" / "runs" / "musique100" / run
    res = {r["question_id"]: r for r in map(json.loads, open(base / "eval" / "results.jsonl", encoding="utf-8"))}
    sc = {r["id"]: r for r in map(json.loads, open(base / "eval" / "score_rows.jsonl", encoding="utf-8"))}
    rc = {r["qid"]: r for r in json.load(open(base / "recall_recheck.json", encoding="utf-8"))}
    rows = {}
    for qid in QIDS:
        r, s, c = res[qid], sc[qid], rc[qid]
        md = (base / "eval" / "traces" / f"{qid}.md").read_text(encoding="utf-8")
        pool = set(re.findall(r"`([^`\s]+__p\d+__s\d+)`", md)) & set(UTEXT)
        qt = tok(QTEXT[qid])
        rerank_tok = sum(qt + tok(UTEXT[u]) for u in pool)
        ctx = [u for u in r["answer_unit_ids"] if u in UTEXT]
        rows[qid] = dict(
            pred=r.get("answer", r.get("prediction", "")), em=s["em"], f1=s["f1"], llm_calls=r["llm_requests"],
            total_tokens=r["total_tokens"] + rerank_tok, llm_tokens=r["total_tokens"],
            latency=r["latency_s"], pool_recall=c["pool_recall"], ctx_recall=c["ctx_recall"],
            ctx_all_gold=int(c["ctx_recall"] == 1), units=len(ctx), ctx_tokens=sum(tok(UTEXT[u]) for u in ctx),
            failure=c["unified_failure"], unit_type="sentence (LLM split)")
    return rows


SYSTEMS = {
    "chunk": load_baseline("chunk", "chunk_musique_ce2feaf67f"),
    "liveledger": load_baseline("liveledger", "liveledger_musique_04cefc1635"),
    "rr_minilm": load_rr("jointfirst_cap2_nogap"),
    "rr_bge": load_rr("jointfirst_cap2_nogap_bge_small"),
}

# per-question CSV
fields = ["pred", "em", "f1", "llm_calls", "llm_tokens", "total_tokens", "latency", "pool_recall", "ctx_recall",
          "units", "failure"]
with open(ROOT / "musique100_system_comparison.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["qid", "hops", "in_orig30", "question", "gold"] + [f"{s}_{k}" for s in SYSTEMS for k in fields])
    gold = {q["id"]: " | ".join([q["answer"]] + q.get("answer_aliases", [])) for q in Q}
    for qid in QIDS:
        w.writerow([qid, HOPS[qid], int(qid in Q30), QTEXT[qid], gold[qid]]
                   + [(round(v, 3) if isinstance(v, float) else v)
                      for s in SYSTEMS for v in (SYSTEMS[s][qid][k] for k in fields)])


def agg(rows, ids):
    n = len(ids)
    m = lambda k: sum(rows[i][k] for i in ids) / n  # noqa: E731
    fc = {k: sum(rows[i]["failure"] == k for i in ids) for k in ("retrieval", "reranking", "generation")}
    return dict(n=n, em=m("em"), f1=m("f1"), llm_calls=m("llm_calls"),
                llm_calls_med=st.median(rows[i]["llm_calls"] for i in ids),
                llm_tokens=m("llm_tokens"), total_tokens=m("total_tokens"), latency=m("latency"),
                latency_p95=sorted(rows[i]["latency"] for i in ids)[int(0.95 * (n - 1))],
                pool_recall=m("pool_recall"), ctx_recall=m("ctx_recall"), ctx_all_gold=m("ctx_all_gold"),
                units=m("units"), ctx_tokens=m("ctx_tokens"),
                llm_tokens_per_correct=sum(rows[i]["llm_tokens"] for i in ids) / max(1, sum(rows[i]["em"] for i in ids)),
                **fc)


subsets = {"all": QIDS, "2hop": [q for q in QIDS if HOPS[q] == 2], "3hop": [q for q in QIDS if HOPS[q] == 3],
           "4hop": [q for q in QIDS if HOPS[q] == 4], "orig30": [q for q in QIDS if q in Q30],
           "new70": [q for q in QIDS if q not in Q30]}
out = []
for s, rows in SYSTEMS.items():
    for sub, ids in subsets.items():
        a = agg(rows, ids)
        out.append({"system": s, "subset": sub, **{k: round(v, 3) if isinstance(v, float) else v for k, v in a.items()}})
with open(ROOT / "musique100_system_comparison_summary.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
for r in out:
    print(json.dumps(r))
