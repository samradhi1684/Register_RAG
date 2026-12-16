"""Per-hop binding analysis of RegisterRAG markdown traces against MuSiQue gold decompositions.

For every requirement R_i (aligned to gold hop i) it records:
  - binding vs gold hop answer (normalized match / containment)
  - whether the gold hop answer appears in the top-10 candidate texts or in the whole pool
  - whether the binding's supporting sentences mention the previous hop's binding (chain consistency)
  - verifier verdict counts
Usage: python tools/hop_binding_analysis.py <run_eval_dir> <questions.json> <units_source> [out.json]
  units_source: path to flat sentence jsonl (v3) or "regex" (rebuild regex units via load_musique)
"""
import json
import re
import string
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def norm(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def match(pred, gold_list):
    p = norm(pred)
    if not p:
        return "empty"
    for g in gold_list:
        g = norm(g)
        if p == g:
            return "exact"
    for g in gold_list:
        g = norm(g)
        if g and (g in p or p in g):
            return "partial"
    return "wrong"


def contains(text, gold_list):
    t = norm(text)
    return any(norm(g) and norm(g) in t for g in gold_list)


def load_units(src, data_path):
    if src != "regex":
        return {json.loads(l)["sentence_id"]: json.loads(l)["text"]
                for l in open(src, encoding="utf-8") if l.strip()}
    from registerrag.data_loaders import load_musique
    _, docs = load_musique(data_path)
    return {f"{d['id']}_s{i}": s for d in docs for i, s in enumerate(d["sentences"])}


def parse_trace(md):
    reqs = re.findall(r"^\| (R\d+) \| (.*?) \| (\w+) \| \w+ \| (.*?) \|$", md, re.M)
    sections = re.split(r"^### (R\d+): ", md, flags=re.M)
    out = {}
    for i in range(1, len(sections), 2):
        rid, body = sections[i], sections[i + 1]
        rows = re.findall(r"^\| \d+ \| `([^`]+)` \| [-\d.]+ \| [-\d.]+ \| (.*?) \| (.*?) \|$", body, re.M)
        pool = re.findall(r"`([^`]+)`", (re.search(r"\*\*Pool beyond top-10:\*\*(.*)", body) or [None, ""])[1])
        b = re.search(r"\*\*Binding extracted:\*\* `(.*?)`", body)
        c = re.search(r"\*\*Confidence:\*\* ([\d.]+)", body)
        sup = re.search(r"\*\*Supporting units:\*\*(.*)", body)
        out[rid] = {
            "top10": [r[0] for r in rows],
            "verdicts": [re.sub(r"[^A-Z_]", "", r[2]) for r in rows],
            "pool": pool,
            "binding": b.group(1) if b else "",
            "confidence": float(c.group(1)) if c else None,
            "support": re.findall(r"`([^`]+)`", sup.group(1)) if sup else [],
        }
    return [(r[0], r[1], r[3]) for r in reqs], out


def main():
    run_dir, data_path, units_src = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    units = load_units(units_src, data_path)
    qs = {q["id"]: q for q in json.load(open(data_path, encoding="utf-8"))}
    res = {r["question_id"]: r for r in map(json.loads, open(run_dir / "results.jsonl", encoding="utf-8"))}

    rows, verdicts = [], Counter()
    for qid, q in qs.items():
        md = (run_dir / "traces" / f"{qid}.md").read_text(encoding="utf-8")
        reqs, secs = parse_trace(md)
        gold_hops = [[d["answer"]] for d in q["question_decomposition"]]
        hops = []
        prev_binding = None
        for i, (rid, need, dep) in enumerate(reqs):
            s = secs.get(rid, {})
            verdicts.update(s.get("verdicts", []))
            gold = gold_hops[i] if i < len(gold_hops) else []
            if i == len(reqs) - 1:                   # last requirement must yield the final answer
                gold = [q["answer"]] + list(q.get("answer_aliases", []))
            top_text = " || ".join(units.get(u, "") for u in s.get("top10", []))
            pool_text = top_text + " || " + " || ".join(units.get(u, "") for u in s.get("pool", []))
            sup_text = " ".join(units.get(u, "") for u in s.get("support", []))
            hops.append({
                "rid": rid, "need": need, "binding": s.get("binding", ""),
                "confidence": s.get("confidence"), "gold": gold[:1],
                "binding_match": match(s.get("binding", ""), gold) if gold else "n/a",
                "gold_in_top10": contains(top_text, gold) if gold else None,
                "gold_in_pool": contains(pool_text, gold) if gold else None,
                "support_mentions_prev": (norm(prev_binding) in norm(sup_text)) if prev_binding else None,
            })
            prev_binding = s.get("binding", "")
        first_bad = next((h for h in hops if h["binding_match"] in ("wrong", "empty")), None)
        r = res[qid]
        if r["em"] == 1:
            cause = "correct"
        elif len(reqs) != len(gold_hops):
            cause = "decomposition_len_mismatch"
        elif first_bad is None:
            cause = "bindings_ok_answer_format"
        elif not first_bad["gold_in_pool"]:
            cause = "retrieval_miss_at_hop"
        elif first_bad["gold_in_top10"]:
            cause = "binding_wrong_gold_in_top10"
        else:
            cause = "binding_wrong_gold_only_in_pool"
        rows.append({"qid": qid, "em": r["em"], "f1": r["f1"], "pred": r["predicted_answer"],
                     "gold": q["answer"], "n_reqs": len(reqs), "n_gold_hops": len(gold_hops),
                     "first_bad_hop": first_bad["rid"] if first_bad else None,
                     "cause": cause, "hops": hops})

    summary = {
        "causes": Counter(r["cause"] for r in rows),
        "verifier_verdicts": verdicts,
        "decomp_len_match": sum(r["n_reqs"] == r["n_gold_hops"] for r in rows),
        "hop_binding_match": Counter(h["binding_match"] for r in rows for h in r["hops"]),
        "wrong_hop_gold_in_top10": sum(1 for r in rows for h in r["hops"]
                                       if h["binding_match"] == "wrong" and h["gold_in_top10"]),
        "wrong_hop_total": sum(1 for r in rows for h in r["hops"] if h["binding_match"] == "wrong"),
        "support_not_mentioning_prev_binding": sum(1 for r in rows for h in r["hops"]
                                                   if h["support_mentions_prev"] is False),
        "dependent_hops": sum(1 for r in rows for h in r["hops"] if h["support_mentions_prev"] is not None),
        "low_conf_wrong": sum(1 for r in rows for h in r["hops"]
                              if h["binding_match"] == "wrong" and (h["confidence"] or 1) <= 0.5),
    }
    print(json.dumps(summary, indent=1, default=dict))
    if len(sys.argv) > 4:
        Path(sys.argv[4]).write_text(json.dumps({"summary": summary, "rows": rows}, indent=1,
                                                ensure_ascii=False, default=dict), encoding="utf-8")


if __name__ == "__main__":
    main()
