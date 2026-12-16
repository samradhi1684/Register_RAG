# Retrieval fusion: Way A (rank fusion) — 2026-12-15

Only the retrieval ranking stack changes; planner, extraction and answer steps are as in the final
setup (`registerrag_v4_replan`, bge-small-en-v1.5, ms-marco-MiniLM-L-6-v2 top 10, qwen2.5:7b,
musique_100_balanced). Same index as the final run.

## What changed (registerrag/pipeline/fusion_retriever.py, `retrieval_fusion`)

| | Legacy (00_baseline) | Way A (01_rrf) |
|---|---|---|
| BM25 + dense per query | 0.5·cosine + 0.5·BM25/max, missing = 0, top 30 | two separate ranked lists, 100 deep each, no score mixing |
| Across queries | RRF over the per-query top-30 lists | one RRF (k=60) over all BM25 / dense lists |
| Earlier answer's article | title boost +1/61, whole article added after the cut | its own ranked list in the same RRF |
| Article named in a root step | added after the cut | its own ranked list in the same RRF |
| Graph expansion | computed, then cut | not used |
| Cut before the cross-encoder | 30 (+ added articles) | one cut, top 100 of the fused list |

Off by default (`retrieval_fusion = "legacy"`), so older profiles run unchanged. `"score"` (Way B) is
implemented but not yet run.

Traces: each trace now ends with **## Ranking Stages**: per step the top 10 of every list (BM25, dense,
prior), the RRF-fused top 10 (with which list#rank each came from), the cross-encoder's final top 10
(with its RRF rank), and the best rank of a gold-paragraph sentence (★) at each stage.

## Results (100 questions)

| | 00_baseline | 01_rrf |
|---|---|---|
| EM / F1 | 0.360 / 0.456 | 0.360 / 0.461 |
| EM 2 / 3 / 4-hop | 0.559 / 0.242 / 0.273 | 0.559 / 0.273 / 0.242 |
| Answer sentence (strict hop recall): in pool | 0.860 | **0.925** |
| … in cross-encoder top 10 | 0.795 | 0.812 |
| … read by extraction (top 5) | 0.744 | 0.758 |
| … reaches the answer call | 0.601 | 0.604 |
| Abstained / answered (correct / wrong) | 41 / 59 (30 / 29) | 44 / 56 (29 / 27) |
| Tokens / q, latency / q | 6678, 13.7 s | 6548, 14.8 s |

Gained 4, lost 4 (see results/comparison.md). The larger, cleaner pool raises answer-sentence recall
from 0.860 to 0.925, but most of the gain is lost at the cross-encoder (strict cascade: reranking
failures 15 → 29), so EM does not move. With 100 candidates instead of ~30 the reranker sees more
distractors; the top-10 rate barely improves.

Note: the "search pool per variant" column of comparison.md reads top_k_multi_query (30) and does not
apply to 01_rrf (lists 100 deep, pool 100).

## Reproduce
```
powershell experiments\fusion\run_all.ps1 -Names 01_rrf
python tools\compare_runs.py experiments\fusion\results 00_baseline=experiments\fusion\runs\00_baseline 01_rrf=experiments\fusion\runs\01_rrf
```

## Is the cross-encoder the bottleneck? (ce_probe.py, no LLM)

Same 293 gold hops, but every step gets the **gold** step question (`#k` → `[Rk]`, with the gold answer of
hop k as the earlier answer); real retrievers and the real reranker (results/ce_probe.json):

| retriever | pool size | in pool | CE top 1 | CE top 5 | CE top 10 | in pool but not CE top 10 |
|---|---|---|---|---|---|---|
| legacy | 34 | 0.969 | 0.754 | 0.925 | 0.949 | 6 hops |
| Way A | 100 | 0.986 | 0.754 | 0.932 | 0.949 | 11 hops |

In the real Way A run 33 hops were in the pool but not in the CE top 10; with the gold step question the
CE puts 27 of those 33 in its top 10. The other 6 are mostly awkward Wikidata-style questions
("What is the shares border with of [R1]?") or underspecified ones ("Who hosted the tournament?").
So the loss at the reranking stage comes from the step question the CE is given (planner wording,
dropped constraints, wrong earlier answer), not from the CE itself.
