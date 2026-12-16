"""Strict (answer-sentence) evidence recall of a finished RegisterRAG run.

The cascade tool (tools/cascade_eval.py) counts a gold PARAGRAPH as found if ANY of its sentences
is present. This tool is stricter: for every hop of a MuSiQue question (question_decomposition) it
finds the ANSWER SENTENCE(S), i.e. the sentences of that hop's gold paragraph
(paragraph_support_idx) that contain the hop's answer, and counts the hop as found at a level only
if one of those sentences is there.

Answer sentence matching, per hop (normalised: lowercase, no punctuation / articles):
  exact  : sentences whose text contains the hop answer (final hop: answer or any answer alias)
  fuzzy  : else, the sentence with the most answer tokens, if it holds >= 60% of them
  none   : else, the hop is left out of strict recall (counted and listed)

Levels, per step of the run (read from the traces + results.jsonl):
  retrieved  : in the retrieved pool (trace "Top-N candidates" table + "Pool beyond top-m")
  reranked   : in the cross-encoder top-m (rank <= top_k_final)
  extraction : in the sentences answer extraction reads (rank <= max(joint_binding_k,
               binding_max_candidates)); approximate: the joint call reads the top SUPPORT
               sentences in rank order
  context    : given to the final answer call (answer_unit_ids)

Reported for both strict (answer sentence) and lenient (any sentence of the gold paragraph):
  hop recall      = found hops / matched hops
  all-hops recall = questions with every matched hop found / questions
overall and per hop type, plus per-question rows.

Usage:
  python tools\\strict_recall.py <run eval dir> <data.json> <sentences_flat.jsonl> [out dir]
  default out dir: <run eval dir>\\..\\strict
"""
from __future__ import annotations

import json
import os
import re
import string
import sys
from collections import defaultdict

LEVELS = ("retrieved", "reranked", "extraction", "context")
ROW = re.compile(r"^\|\s*(\d+)\s*\|\s*`([^`]+)`\s*\|", re.M)
POOL = re.compile(r"\*\*Pool beyond top-\d+:\*\*(.*)$", re.M)
UID = re.compile(r"`([^`\s]+)`")
_PUNCT = set(string.punctuation)


def norm(s: str) -> str:
    s = "".join(ch for ch in (s or "").lower() if ch not in _PUNCT)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def answer_sentences(sents: list[dict], answers: list[str]) -> tuple[list[str], str]:
    """-> (sentence ids holding the answer, 'exact' | 'fuzzy' | 'none')."""
    keys = [norm(a) for a in answers if norm(a)]
    exact = [s["sentence_id"] for s in sents
             if any(f" {k} " in f" {norm(s['text'])} " for k in keys)]
    if exact:
        return exact, "exact"
    best, best_share = None, 0.0
    for s in sents:
        toks = set(norm(s["text"]).split())
        for k in keys:
            kt = k.split()
            share = sum(t in toks for t in kt) / len(kt)
            if share > best_share:
                best, best_share = s["sentence_id"], share
    if best and best_share >= 0.6:
        return [best], "fuzzy"
    return [], "none"


def levels_from_trace(md: str, top_m: int, read_k: int) -> dict[str, set]:
    out = {lvl: set() for lvl in ("retrieved", "reranked", "extraction")}
    for rank, uid in ROW.findall(md):
        r = int(rank)
        out["retrieved"].add(uid)
        if r <= top_m:
            out["reranked"].add(uid)
        if r <= read_k:
            out["extraction"].add(uid)
    for line in POOL.findall(md):
        out["retrieved"] |= set(UID.findall(line))
    return out


STEP =re.compile(r"^### (R[\w]+): ", re.M)
WIN = re.compile(r"^\*\*Shown with neighbours:\*\*(.*)$", re.M)
WINDOWS = (1, 2, -1)     # what-if neighbour windows: +-1, +-2 sentences, whole paragraph


def windows_from_trace(md: str) -> dict[str, set]:
    """support_window runs: hit sentence id -> ids shown with it (the trace's neighbour lines)."""
    out: dict[str, set] = {}
    for line in WIN.findall(md):
        for part in line.split(";"):
            ids = UID.findall(part)
            if ids:
                out.setdefault(ids[0], set()).update(ids[1:])
    return out


def window_ids(uid: str, w: int, order: dict) -> set:
    """+-w neighbours of a sentence in its paragraph (w < 0: whole paragraph), from the dataset."""
    pid = uid.rsplit("__s", 1)[0]
    sents = order.get(pid)
    if not sents or uid not in sents:
        return {uid}
    i = sents.index(uid)
    return set(sents) if w < 0 else set(sents[max(0, i - w): i + w + 1])


def leak_from_trace(md: str) -> list[dict]:
    """Earlier-hop leak, per step that depends on others: is the step's top-1 (and how many of
    its top-5) reranked sentences the sentence an earlier step took its answer from (that step's
    first evidence id in the Working Register)?"""
    req_sec = md.split("## Requirements", 1)[-1].split("##", 1)[0]
    deps = {}
    for line in req_sec.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 5 and re.fullmatch(r"R[\w]+", cells[0]):
            deps[cells[0]] = [d.strip() for d in cells[4].split(",") if re.fullmatch(r"R[\w]+", d.strip())]
    reg_sec = md.split("## Working Register", 1)[-1].split("## Proof", 1)[0]
    holder = {}
    for line in reg_sec.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 5 and re.fullmatch(r"R[\w]+", cells[0]) and "Supported" in cells[2]:
            ids = UID.findall(cells[4])
            if ids:
                holder[cells[0]] = ids[0]

    def ancestors(rid):
        seen, stack = set(), list(deps.get(rid, []))
        while stack:
            d = stack.pop()
            if d not in seen:
                seen.add(d)
                stack.extend(deps.get(d, []))
        return seen

    out = []
    parts = STEP.split(md)
    for i in range(1, len(parts) - 1, 2):
        rid, body = parts[i], parts[i + 1].split("\n## ", 1)[0]
        anc = ancestors(rid)
        if not anc:
            continue
        earlier = {holder[a] for a in anc if a in holder}
        if not earlier:
            continue
        ranked = [uid for rank, uid in ROW.findall(body)]
        out.append({"step": rid, "top1_leak": bool(ranked) and ranked[0] in earlier,
                    "top5_leaks": sum(u in earlier for u in ranked[:5])})
    return out


def _stats(rows: list[dict]) -> dict:
    out = {"questions": len(rows),
           "hops": sum(len(r["hops"]) for r in rows),
           "hops_matched": sum(1 for r in rows for h in r["hops"] if h["match"] != "none"),
           "hops_fuzzy": sum(1 for r in rows for h in r["hops"] if h["match"] == "fuzzy")}
    steps = [s for r in rows for s in r.get("leak", [])]
    out["dependent_steps"] = len(steps)
    out["leak_top1_rate"] = round(sum(s["top1_leak"] for s in steps) / len(steps), 4) if steps else None
    out["leak_top5_mean"] = round(sum(s["top5_leaks"] for s in steps) / len(steps), 4) if steps else None
    mh = [h for r in rows for h in r["hops"] if h["match"] != "none"]
    for w in WINDOWS:
        out[f"whatif_strict_extraction_w{w}"] = (
            round(sum(h["whatif_extraction"][str(w)] for h in mh) / len(mh), 4) if mh else None)
    for mode in ("strict", "lenient"):
        for lvl in LEVELS:
            hops = [h for r in rows for h in r["hops"] if h["match"] != "none"]
            found = sum(h[mode][lvl] for h in hops)
            allq = sum(1 for r in rows
                       if all(h[mode][lvl] for h in r["hops"] if h["match"] != "none"))
            out[f"{mode}_hop_recall_{lvl}"] = round(found / len(hops), 4) if hops else None
            out[f"{mode}_all_hops_{lvl}"] = round(allq / len(rows), 4) if rows else None
    return out


def main(eval_dir: str, data_path: str, sent_path: str, out_dir: str | None = None) -> dict:
    out_dir = out_dir or os.path.join(os.path.dirname(os.path.normpath(eval_dir)), "strict")
    os.makedirs(out_dir, exist_ok=True)
    cfg = json.load(open(os.path.join(eval_dir, "config.json"), encoding="utf-8"))
    top_m = int(cfg.get("top_k_final", 10))
    read_k = max(int(cfg.get("joint_binding_k", 5)) if cfg.get("joint_binding_first") else 0,
                 int(cfg.get("binding_max_candidates", 0) or 0)) or top_m

    raw = {q["id"]: q for q in json.load(open(data_path, encoding="utf-8"))}
    by_par = defaultdict(list)
    with open(sent_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                s = json.loads(line)
                by_par[s["paragraph_id"]].append(s)

    order = {pid: [x["sentence_id"] for x in sorted(v, key=lambda x: x["sentence_idx"])]
             for pid, v in by_par.items()}
    windowed = int(cfg.get("support_window", 0) or 0)

    rows = []
    with open(os.path.join(eval_dir, "results.jsonl"), encoding="utf-8") as f:
        results = [json.loads(x) for x in f if x.strip()]
    for r in results:
        qid = r["question_id"]
        q = raw[qid]
        tname = os.path.basename((r.get("trace_path") or "").replace("\\", "/")) or f"{qid}.md"
        tpath = os.path.join(eval_dir, "traces", tname)
        if not os.path.exists(tpath):
            tpath = os.path.join(eval_dir, "traces", f"{qid}.md")
        md = open(tpath, encoding="utf-8").read()
        have = levels_from_trace(md, top_m, read_k)
        have["context"] = set(r.get("answer_unit_ids") or [])
        hits_extraction = set(have["extraction"])
        # support_window runs: count what the LLM was shown (hit + its neighbours)
        wins = windows_from_trace(md)
        for lvl in ("reranked", "extraction", "context"):
            have[lvl] = have[lvl] | {u for h in have[lvl] for u in wins.get(h, ())}
        steps = q["question_decomposition"]
        hops = []
        for i, st in enumerate(steps):
            pid = f"{qid}__p{st['paragraph_support_idx']}"
            sents = by_par.get(pid, [])
            answers = [st["answer"]] + (q.get("answer_aliases", []) + [q["answer"]]
                                        if i == len(steps) - 1 else [])
            ans_ids, match = answer_sentences(sents, answers)
            par_ids = {s["sentence_id"] for s in sents}
            hops.append({
                "hop": i + 1, "paragraph": pid, "answer": st["answer"], "match": match,
                "answer_sentences": ans_ids,
                "strict": {lvl: bool(set(ans_ids) & have[lvl]) for lvl in LEVELS},
                "lenient": {lvl: bool(par_ids & have[lvl]) for lvl in LEVELS},
                # what-if: extraction hits shown with +-w neighbours (w=-1: whole paragraph)
                "whatif_extraction": {str(w): bool(set(ans_ids) & {u for h in hits_extraction
                                                                    for u in window_ids(h, w, order)})
                                      for w in WINDOWS},
            })
        m = re.match(r"(\d+)hop", qid)
        rows.append({"id": qid, "type": f"{m.group(1)}hop" if m else "other", "hops": hops,
                     "leak": leak_from_trace(md)})

    by_type = defaultdict(list)
    for x in rows:
        by_type[x["type"]].append(x)
    summary = {"eval_dir": eval_dir, "top_m": top_m, "extraction_read_k": read_k,
               "support_window": windowed,
               "overall": _stats(rows), "by_type": {t: _stats(v) for t, v in sorted(by_type.items())}}
    with open(os.path.join(out_dir, "strict_rows.jsonl"), "w", encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "strict_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    rep = _report(summary, rows)
    with open(os.path.join(out_dir, "strict_report.md"), "w", encoding="utf-8") as f:
        f.write(rep)
    print(rep)
    return summary


def _f(v):
    return "-" if v is None else f"{v:.3f}"


def _report(s: dict, rows: list[dict]) -> str:
    o = s["overall"]
    L = ["# Strict evidence recall (answer sentence vs any sentence of the gold paragraph)", "",
         f"Run: `{s['eval_dir']}`  ", f"top-m reranked = {s['top_m']}, extraction reads top "
         f"{s['extraction_read_k']}, support_window = {s.get('support_window', 0)} "
         "(with a window, reranked / extraction / context count the neighbours shown too)  ",
         f"Hops: {o['hops']}, answer sentence found for {o['hops_matched']} "
         f"({o['hops_fuzzy']} by token overlap); the rest are left out.", "",
         "Hop recall (share of gold hops whose evidence is present):", "",
         "| type | measure | retrieved | reranked | extraction | context |", "|---|---|---|---|---|---|"]
    for name, st in [("all", o)] + list(s["by_type"].items()):
        for mode in ("lenient", "strict"):
            L.append(f"| {name} | {mode} | " + " | ".join(_f(st[f'{mode}_hop_recall_{l}']) for l in LEVELS) + " |")
    L += ["", "All-hops recall (share of questions with every hop's evidence present):", "",
          "| type | measure | retrieved | reranked | extraction | context |", "|---|---|---|---|---|---|"]
    for name, st in [("all", o)] + list(s["by_type"].items()):
        for mode in ("lenient", "strict"):
            L.append(f"| {name} | {mode} | " + " | ".join(_f(st[f'{mode}_all_hops_{l}']) for l in LEVELS) + " |")
    L += ["", "Earlier-hop leak (steps that depend on an earlier step with an answer): top-1 = share of such steps whose top reranked sentence is the sentence an earlier step took its answer from; top-5 = mean number of such sentences in the step's top 5.", "",
          "| type | dependent steps | top-1 leak | top-5 leaks (mean) |", "|---|---|---|---|"]
    for name, st in [("all", o)] + list(s["by_type"].items()):
        L.append(f"| {name} | {st['dependent_steps']} | {_f(st['leak_top1_rate'])} | {_f(st['leak_top5_mean'])} |")
    L += ["", "What-if (from the extraction hits only): strict hop recall at extraction if each of the "
          "top sentences extraction reads were shown with its neighbours (+-1, +-2 sentences, whole "
          "paragraph).", "", "| type | as run | +-1 | +-2 | paragraph |", "|---|---|---|---|---|"]
    for name, st in [("all", o)] + list(s["by_type"].items()):
        L.append(f"| {name} | {_f(st['strict_hop_recall_extraction'])} | "
                 + " | ".join(_f(st[f'whatif_strict_extraction_w{w}']) for w in WINDOWS) + " |")
    none = [(r["id"], h["hop"], h["answer"]) for r in rows for h in r["hops"] if h["match"] == "none"]
    L += ["", f"Hops with no answer sentence found ({len(none)}):", ""]
    L += [f"- `{q}` hop {h}: {a!r}" for q, h, a in none] or ["- none"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(*sys.argv[1:5])
