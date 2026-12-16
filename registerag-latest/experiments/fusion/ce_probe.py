"""Is the cross-encoder the bottleneck? Gold step questions (#k -> [Rk] with the gold answer of hop k
as the earlier binding), real retrievers (legacy and Way A) and the real reranker. No LLM calls."""
import json, os, re, sys
from collections import defaultdict
ROOT = "C:/workspace/phase-1/registerrag_clean"; sys.path.insert(0, ROOT)
from registerrag.config import Config
from registerrag.corpus.indexer import HybridIndex
from registerrag.corpus.graph import EvidenceGraph
from registerrag.models import Requirement, RegisterEntry
from registerrag.pipeline.retriever import Retriever
from registerrag.pipeline.fusion_retriever import FusionRetriever
from registerrag.pipeline.verifier import CrossEncoderVerifier

cfg = Config()
for k, v in json.load(open(ROOT + "/profiles/registerrag_v4_replan.json")).items():
    if hasattr(cfg, k): setattr(cfg, k, v)
cfg.embedding_model = "BAAI/bge-small-en-v1.5"
cfg.index_dir = ROOT + "/runs/musique100_balanced/bge_v4_replan/index"
idx = HybridIndex.load(cfg.index_dir, cfg); graph = EvidenceGraph.load(cfg.index_dir + "/graph.pkl")
data = {q["id"]: q for q in json.load(open(ROOT + "/../musique_100_balanced.json", encoding="utf-8"))}
strict = [json.loads(l) for l in open(ROOT + "/experiments/fusion/runs/01_rrf/strict/strict_rows.jsonl", encoding="utf-8")]
S = {json.loads(l)["sentence_id"]: json.loads(l) for l in open(ROOT + "/../musique_100_balanced_sentences_flat.jsonl", encoding="utf-8")}
text2ids = defaultdict(set)
for u in idx.units: text2ids[u.text].add(u.unit_id)

legacy = Retriever(idx, graph, cfg)
fcfg = Config(**{**cfg.__dict__}); fcfg.retrieval_fusion = "rrf"
fusion = FusionRetriever(idx, graph, fcfg)
ver = CrossEncoderVerifier(cfg.verifier_model)

def rank_of(cands, gold):
    return next((i + 1 for i, c in enumerate(cands) if c.unit.unit_id in gold), None)

rows = []
for r in strict:
    q = data[r["id"]]; dec = q["question_decomposition"]
    for i, h in enumerate(r["hops"]):
        if h["match"] == "none": continue
        sq = dec[i]["question"]
        refs = [int(x) for x in re.findall(r"#(\d+)", sq)]
        sq = re.sub(r"#(\d+)", lambda m: f"[R{m.group(1)}]", sq)
        if ">>" in sq:
            a, rel = [x.strip() for x in sq.split(">>", 1)]
            sq = f"What is the {rel} of {a}?"
        req = Requirement(id=f"R{i+1}", information_need=sq, depends_on=[f"R{k}" for k in refs],
                          expected_answer_type="fact", criticality="required")
        reg = {f"R{k}": RegisterEntry(f"R{k}", dec[k-1]["answer"], "supported", 0.9, []) for k in refs}
        gold = set()
        for a in h["answer_sentences"]: gold |= text2ids.get(S[a]["text"], set())
        out = {"qid": r["id"], "hop": i + 1, "query": sq, "real": h["strict"]}
        for name, ret in (("legacy", legacy), ("wayA", fusion)):
            ret.set_question(q["question"])
            cands = ret.retrieve(req, reg)
            ranked = ver.rerank(req, cands, top_k=10, register=reg)
            out[name] = {"pool": len(cands), "in_pool": rank_of(cands, gold) is not None,
                         "ce_rank": rank_of(ranked, gold)}
        rows.append(out)

n = len(rows)
print(f"{n} gold hops, gold step questions\n")
print("| retriever | pool size | in pool | CE top 1 | CE top 5 | CE top 10 | lost at CE (in pool, not top 10) |")
print("|---|---|---|---|---|---|---|")
for name in ("legacy", "wayA"):
    ps = sum(o[name]["pool"] for o in rows) / n
    ip = sum(o[name]["in_pool"] for o in rows)
    t = lambda k: sum(1 for o in rows if o[name]["ce_rank"] and o[name]["ce_rank"] <= k)
    print(f"| {name} | {ps:.0f} | {ip/n:.3f} | {t(1)/n:.3f} | {t(5)/n:.3f} | {t(10)/n:.3f} | {(ip - t(10))/n:.3f} ({ip - t(10)}) |")
real = [o["real"] for o in rows]
print(f"\nReal Way A run (planner's step questions, its own earlier answers): in pool "
      f"{sum(x['retrieved'] for x in real)/n:.3f}, CE top 10 {sum(x['reranked'] for x in real)/n:.3f}")
both = [o for o in rows if o["real"]["retrieved"] and not o["real"]["reranked"]]
ok = sum(1 for o in both if o["wayA"]["ce_rank"] and o["wayA"]["ce_rank"] <= 10)
print(f"Real-run hops lost at the CE: {len(both)}; with the gold step question the CE puts {ok} of them in its top 10")
json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ce_probe.json"), "w"), indent=1)
