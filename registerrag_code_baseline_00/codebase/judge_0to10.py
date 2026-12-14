"""LLM-as-judge, 0-10 scale, applied identically to ChunkRAG, LiveLedger and RegisterRAG (MiniLM best)
on the MuSiQue-100 set.  Judge = local Ollama model (default gemma3:27b: different family from
the qwen2.5:7b generator, so no self-grading bias), temperature 0, JSON mode.
Correct = score > THRESH (default 7, i.e. 8-10).

Usage: python judge_0to10.py [judge_model] [thresh]
Writes judge10_<system>.jsonl (cached/resumable) and judge10_summary.csv
"""
import csv
import json
import re
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = sys.argv[1] if len(sys.argv) > 1 else "gemma3:27b"
THRESH = float(sys.argv[2]) if len(sys.argv) > 2 else 7
SYSTEMS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["chunk", "liveledger", "rr_minilm"]
RR_RUNS = {"rr_minilm": "jointfirst_cap2_nogap", "rr_regex": "jointfirst_cap2_nogap_regex", "rr_bge": "jointfirst_cap2_nogap_bge_small"}
OLLAMA = "http://localhost:11434/api/chat"

SYSTEM = """You are a strict but fair grader for a question-answering benchmark.
Compare the ANSWER TO GRADE with the REFERENCE ANSWER(S) (any one reference is acceptable) and
score how correct it is from 0 to 10:

10 = same fact as a reference (wording, abbreviations, numbers vs number words, a shorter or
     longer phrasing, or extra correct detail do not matter)
8-9 = correct, with only a trivial difference (slightly less or more specific in a way that
     does not change the fact, e.g. "Talca" for "Talca Province")
5-7 = partly correct: right general area but missing something the question asks for, less
     specific than required (e.g. year only when a month+year is asked), or one of several parts
2-4 = mostly wrong but related (right type of thing, wrong entity / an intermediate step of
     the reasoning chain instead of the final answer)
0-1 = wrong, contradicts the reference, answers a different question, or says the
     information is not available / "no" / "none"

Judge only the answer against the reference; do not use your own knowledge to overrule the
reference. Return ONLY JSON: {"score": <integer 0-10>, "reason": "<max 15 words>"}"""


def ask(question, refs, pred):
    user = (f"QUESTION: {question}\nREFERENCE ANSWER(S): " + " | ".join(refs)
            + f"\nANSWER TO GRADE: {pred}")
    body = {"model": MODEL, "stream": False, "format": "json",
            "options": {"temperature": 0, "seed": 0, "num_ctx": 4096, "num_predict": 80},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]}
    for attempt in range(3):
        try:
            req = urllib.request.Request(OLLAMA, json.dumps(body).encode(), {"Content-Type": "application/json"})
            txt = json.loads(urllib.request.urlopen(req, timeout=600).read())["message"]["content"]
            m = re.search(r'"score"\s*:\s*"?(\d+(?:\.\d+)?)', txt)
            if m:
                r = re.search(r'"reason"\s*:\s*"([^"]*)', txt)
                return min(10.0, float(m.group(1))), (r.group(1) if r else "")
        except Exception as e:  # noqa: BLE001
            txt = f"ERR {e}"
        time.sleep(1)
    return 0.0, f"unparsed: {txt[:80]}"


Q = {q["id"]: q for q in json.load(open(ROOT / "musique_100_sample.json", encoding="utf-8"))}
REFS = {i: [q["answer"]] + q.get("answer_aliases", []) for i, q in Q.items()}


def preds(system):
    if system in RR_RUNS:
        p = ROOT / f"registerrag_clean/runs/musique100/{RR_RUNS[system]}/eval/results.jsonl"
        return {r["question_id"]: (r["predicted_answer"], r["em"]) for r in map(json.loads, open(p, encoding="utf-8"))}
    d = {"chunk": "chunk_musique_ce2feaf67f", "liveledger": "liveledger_musique_04cefc1635"}[system]
    return {r["qid"]: (r["prediction"], r["em"])
            for r in map(json.loads, open(ROOT / "runs_musique100" / d / "results.jsonl", encoding="utf-8"))}


# RegisterRAG strict EM comes from the alias-aware score_rows, not results.jsonl
RR_EM = {s: {r["id"]: r["em"] for r in map(json.loads, open(
    ROOT / f"registerrag_clean/runs/musique100/{d}/eval/score_rows.jsonl", encoding="utf-8"))} for s, d in RR_RUNS.items() if s in SYSTEMS}

summary = []
tag = MODEL.replace(":", "-").replace("/", "-")
for system in SYSTEMS:
    out = ROOT / f"judge10_{tag}_{system}.jsonl"
    done = {}
    if out.exists():
        done = {r["qid"]: r for r in map(json.loads, open(out, encoding="utf-8"))}
    P = preds(system)
    with open(out, "a", encoding="utf-8") as f:
        for k, qid in enumerate(Q):
            if qid in done:
                continue
            pred, em = P[qid]
            if system in RR_RUNS:
                em = RR_EM[system][qid]
            t = time.time()
            s, why = ask(Q[qid]["question"], REFS[qid], pred if pred not in (None, "") else "(no answer)")
            row = {"qid": qid, "hops": int(qid[0]), "pred": pred, "gold": REFS[qid], "em": em, "score": s, "reason": why}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            done[qid] = row
            print(f"[{system} {k + 1}/100] {s:4.1f} em={em:.0f} {time.time() - t:4.1f}s  {str(pred)[:40]!r} vs {REFS[qid][0][:40]!r}", flush=True)
    rows = list(done.values())
    corr = [r for r in rows if r["score"] > THRESH]
    by_hop = {h: sum(r["score"] > THRESH for r in rows if r["hops"] == h) for h in (2, 3, 4)}
    summary.append({
        "system": system, "judge": MODEL, "n": len(rows), "strict_em_correct": int(sum(r["em"] for r in rows)),
        f"judge_correct_gt{THRESH:g}": len(corr), "judge_acc": round(len(corr) / len(rows), 3),
        "mean_score": round(sum(r["score"] for r in rows) / len(rows), 2),
        "em1_but_judge_le_thresh": sum(r["em"] == 1 and r["score"] <= THRESH for r in rows),
        "em0_but_judge_gt_thresh": sum(r["em"] == 0 and r["score"] > THRESH for r in rows),
        "correct_2hop": by_hop[2], "correct_3hop": by_hop[3], "correct_4hop": by_hop[4],
        "score_hist": dict(sorted(Counter(int(r["score"]) for r in rows).items())),
    })
with open(ROOT / f"judge10_{tag}_summary{"" if len(sys.argv) <= 3 else "_" + "_".join(SYSTEMS)}.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0]))
    w.writeheader()
    w.writerows(summary)
for s in summary:
    print(json.dumps(s))
