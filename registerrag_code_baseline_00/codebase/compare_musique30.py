"""Per-question comparison of 4 systems on the 30-question MuSiQue sample.

Systems: ChunkRAG, LiveLedger, RegisterRAG (LLM v3 sentences), RegisterRAG (regex sentences).
Writes:
  musique30_system_comparison.csv          one row per question, 4 answers side by side
  musique30_system_comparison_summary.csv  one row per system (overall + per-hop metrics)
EM/F1 are recomputed with ONE scorer for all systems (SQuAD normalisation, max over
gold answer + answer_aliases), and each system's own reported EM is kept alongside.
Token counts are as each system logged them: Chunk/LiveLedger count with tiktoken cl100k,
RegisterRAG with Ollama's qwen2.5 token counts -- close but not identical tokenizers.
"""
import csv
import json
import re
import string
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "musique_30_sample.json"
RR = ROOT / "registerrag_clean" / "runs" / "musique30"
SYSTEMS = {
    "chunk": ("ChunkRAG", ROOT / "runs_musique30/chunk_musique_cba65224f4/results.jsonl",
              "chunk (256 words, 50 overlap, top-5)"),
    "liveledger": ("LiveLedger", ROOT / "runs_musique30/liveledger_musique_143533af31/results.jsonl",
                   "sentence (from 256-word chunks, agentic search)"),
    "rr_llm": ("RegisterRAG LLM sentences", RR / "v3_sentences/eval",
               "sentence (qwen2.5:7b split + coref, v3)"),
    "rr_regex": ("RegisterRAG regex sentences", RR / "regex_baseline/eval",
                 "sentence (regex split)"),
}


def norm(s):
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(pred, gold):
    p, g = norm(pred).split(), norm(gold).split()
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if not p or not g or same == 0:
        return 0.0
    pr, rc = same / len(p), same / len(g)
    return 2 * pr * rc / (pr + rc)


def score(pred, golds):
    return (max(float(norm(pred) == norm(g)) for g in golds), max(f1(pred, g) for g in golds))


def load_ll(path):
    out = {}
    for r in map(json.loads, open(path, encoding="utf-8")):
        out[r["qid"]] = {
            "answer": r["prediction"], "own_em": r["em"], "own_f1": r["f1"],
            "total_tokens": r["total_tokens_processed"], "peak_prompt_tokens": r["peak_prompt_tokens"],
            "llm_calls": sum(v for k, v in r["calls"].items() if k in ("generator", "compiler")),
            "units_in_context": len(r["selected"]), "ctx_doc_recall": r["retrieval"].get("ctx_doc_recall"),
            "latency_s": r["latency_s"], "failure": r.get("failure_category", ""),
        }
    return out


def load_rr(run_dir):
    own = {r["id"]: r for r in map(json.loads, open(run_dir / "score_rows.jsonl", encoding="utf-8"))}
    out = {}
    for r in map(json.loads, open(run_dir / "results.jsonl", encoding="utf-8")):
        q = r["question_id"]
        out[q] = {
            "answer": r["predicted_answer"], "own_em": own[q]["em"], "own_f1": own[q]["f1"],
            "total_tokens": r["total_tokens"], "peak_prompt_tokens": None,
            "llm_calls": r["llm_requests"], "units_in_context": len(r["proof_unit_ids"]),
            "ctx_doc_recall": own[q]["doc_recall"], "latency_s": r["latency_s"],
            "failure": r.get("failure_type", ""),
        }
    return out


def main():
    qs = json.load(open(DATA, encoding="utf-8"))
    res = {k: (load_ll(p) if k in ("chunk", "liveledger") else load_rr(p)) for k, (_, p, _) in SYSTEMS.items()}

    rows = []
    for q in qs:
        golds = [q["answer"]] + list(q.get("answer_aliases") or [])
        row = {"question_id": q["id"], "hops": int(q["id"][0]), "question": q["question"],
               "gold_answer": q["answer"], "gold_aliases": " | ".join(q.get("answer_aliases") or [])}
        for k in SYSTEMS:
            r = res[k][q["id"]]
            em, f = score(r["answer"], golds)
            r["em"], r["f1"] = em, f
            row.update({
                f"{k}_answer": r["answer"], f"{k}_em": em, f"{k}_f1": round(f, 3),
                f"{k}_total_tokens": r["total_tokens"], f"{k}_llm_calls": r["llm_calls"],
                f"{k}_units_in_context": r["units_in_context"], f"{k}_retrieval_unit": SYSTEMS[k][2],
                f"{k}_failure": r["failure"],
            })
        row["n_systems_correct"] = int(sum(row[f"{k}_em"] for k in SYSTEMS))
        row["correct_by"] = ",".join(k for k in SYSTEMS if row[f"{k}_em"] == 1) or "none"
        rows.append(row)

    out = ROOT / "musique30_system_comparison.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summ = []
    for k, (name, _, unit) in SYSTEMS.items():
        rs = list(res[k].values())
        n = len(rs)
        s = {"system": name, "retrieval_unit": unit, "n": n,
             "em": round(sum(r["em"] for r in rs) / n, 3), "f1": round(sum(r["f1"] for r in rs) / n, 3),
             "own_reported_em": round(sum(r["own_em"] for r in rs) / n, 3),
             "own_reported_f1": round(sum(r["own_f1"] for r in rs) / n, 3)}
        for h in (2, 3, 4):
            hr = [res[k][q["id"]] for q in qs if q["id"].startswith(f"{h}hop")]
            s[f"em_{h}hop"] = round(sum(r["em"] for r in hr) / len(hr), 3)
            s[f"f1_{h}hop"] = round(sum(r["f1"] for r in hr) / len(hr), 3)
        s.update({
            "partial_credit_qs": sum(0 < r["f1"] < 1 for r in rs),
            "mean_total_tokens": round(sum(r["total_tokens"] for r in rs) / n),
            "mean_llm_calls": round(sum(r["llm_calls"] for r in rs) / n, 2),
            "mean_units_in_context": round(sum(r["units_in_context"] for r in rs) / n, 2),
            "mean_ctx_doc_recall": round(sum((r["ctx_doc_recall"] or 0) for r in rs) / n, 3),
            "mean_latency_s": round(sum(r["latency_s"] for r in rs) / n, 2),
            "tokens_per_correct": round(sum(r["total_tokens"] for r in rs) / max(1, sum(r["em"] for r in rs))),
        })
        summ.append(s)
    sout = ROOT / "musique30_system_comparison_summary.csv"
    with open(sout, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0].keys()))
        w.writeheader()
        w.writerows(summ)

    for s in summ:
        print(json.dumps(s))
    print("correct_by:", Counter(r["correct_by"] for r in rows))
    print("n_systems_correct:", Counter(r["n_systems_correct"] for r in rows))
    print(f"wrote {out} and {sout}")


if __name__ == "__main__":
    main()
