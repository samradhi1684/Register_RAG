# Experiment: larger candidate pool before the cross-encoder (30 -> 50)

Started 2026-12-03. Base: the final run `runs/musique100_balanced/bge_v4_replan` (profile
`registerrag_v4_replan`, bge-small-en-v1.5, ms-marco-MiniLM-L-6-v2 top 10, extraction 5/2,
qwen2.5:7b, 100 questions of `musique_100_balanced.json`).

Question: in the baseline the answer sentence of a hop is in the candidate pool for only 86% of
hops (strict "retrieved" 0.860). If the first stage passes 50 candidates instead of 30 and the
cross-encoder picks the top 10 from them, do more answer sentences survive, and does EM improve?

## What changes

Only `top_k_multi_query` 30 -> 50. In the multi-query path (`pipeline/retriever.py`
`_retrieve_multi`) this value is both:
- the depth of each query variant's hybrid (BM25 + dense) search, and
- the size of the RRF-fused pool handed to the cross-encoder.

Everything else (query variants, graph expansion, title boost, entity anchor, top_k_final 10,
extraction 5/2, backtracking, replan) is unchanged. No code change.

| run | `top_k_multi_query` |
|---|---|
| `00_baseline` | 30 (final run) |
| `01_pool50` | 50 |

## Result (2026-12-03)

Strict recall: share of the 293 gold hops whose answer sentence is present at each point.

| run | in pool (retrieved) | reranked top 10 | extraction top 5 | answer call | all hops in pool (questions) |
|---|---|---|---|---|---|
| 00_baseline (30) | 0.860 (252) | 0.795 (233) | 0.744 (218) | 0.601 | 68 |
| 01_pool50 (50) | **0.887 (260)** | 0.805 (236) | 0.758 (222) | 0.608 | 73 |

| run | EM | F1 | 2 / 3 / 4-hop EM | abstained / answered | correct / wrong | accuracy of answers given | leak top-1 | tokens / q |
|---|---|---|---|---|---|---|---|---|
| 00_baseline | 0.360 | 0.456 | 0.559 / 0.242 / 0.273 | 41 / 59 | 30 / 29 | 0.508 | 13.5% | 6678 |
| 01_pool50 | **0.380** | **0.476** | 0.559 / 0.273 / 0.303 | 38 / 62 | **33 / 29** | **0.532** | 12.1% | 6389 |

Question-level: +2 / −0. All 30 baseline-correct questions stay correct, and none becomes wrong.
Gained: `3hop1__622497_160088_73916` ('American' → '$72,641') and
`4hop1__105773_457883_650651_7262` ('Johnny Dare' → 'Walter Sabo'). One more baseline-abstained
question is now answered correctly, but it was already EM-correct in the baseline.

### Reading

- **A larger pool helps, with no losses.** 8 more answer sentences enter the pool
  (0.860 → 0.887), and the questions with every hop in the pool go from 68 to 73. EM 0.36 → 0.38;
  3-hop and 4-hop gain, 2-hop is unchanged.
- **Only part of the gain survives reranking.** Of the 8 extra hops in the pool, the cross-encoder
  puts 3 in its top 10 and 4 more reach extraction overall. The rest are ranked below 10: they now
  lose at the reranking stage instead of the retrieval stage (cascade: retrieval failures 25 → 20,
  reranking failures 15 → 21).
- **Unlike the other "more" changes, accuracy does not drop.** The extra answers are correct
  (correct 30 → 33, wrong 29 → 29, accuracy 0.508 → 0.532). A larger pool changes *which* sentences
  reach the top 10, not *how many* the LLM reads, so it adds no distractors.
- **Cost:** the cross-encoder scores up to ~50 pairs per step instead of ~30; LLM tokens are
  slightly lower (fewer failed steps to retry). Latency is not comparable (this run reused the LLM
  cache).
- 33 hops (11%) are still not in the pool at 50. Those need different queries or units (title
  prefix, entity article, paragraph-first), not only a deeper list.

**Recommendation:** use `top_k_multi_query = 50`. It is a free gain. Next: combine with the
neighbour fallback (best EM so far, 0.41), and try 100.

## Layout

```
profiles/<run>.json            full profile per run
runs/<run>/eval/               config.json, results.jsonl, score.json, summary.json, traces/
runs/<run>/{cascade,abstain,strict}/ and *.log
cache/<run>-qwen2.5-7b.sqlite  LLM cache after the run
results/                       comparison.md|json
run_all.ps1, run_all.log       driver script and its start / finish times
```

## Reproduce

```
cd registerrag_clean
powershell -ExecutionPolicy Bypass -File experiments\candidate_pool\run_all.ps1
python tools\compare_runs.py experiments\candidate_pool\results 00_baseline=experiments\candidate_pool\runs\00_baseline 01_pool50=experiments\candidate_pool\runs\01_pool50
```
