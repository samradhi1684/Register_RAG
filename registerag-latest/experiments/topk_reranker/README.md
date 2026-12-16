# Experiment: cross-encoder top-k and reranker model

Started 2026-12-02. Base: the final run `runs/musique100_balanced/bge_v4_replan`
(profile `registerrag_v4_replan`, embedding BAAI/bge-small-en-v1.5, LLM qwen2.5:7b via Ollama,
100 questions from `musique_100_balanced.json`, 2/3/4-hop = 34/33/33).

## Runs

| run | cross-encoder | top-k reranked per step (`top_k_final`) |
|---|---|---|
| `00_baseline` (copy of the final run's eval, cascade, abstain) | cross-encoder/ms-marco-MiniLM-L-6-v2 | 10 |
| `01_k20_msmarco` | cross-encoder/ms-marco-MiniLM-L-6-v2 | **20** |
| `02_k10_bge` | **BAAI/bge-reranker-v2-m3** | 10 |
| `03_k20_bge` | **BAAI/bge-reranker-v2-m3** | **20** |
| `04_extract10x4` | cross-encoder/ms-marco-MiniLM-L-6-v2 | 10, and answer extraction reads the top **10** together then **4** one at a time (was 5 / 2) |

Only the reranking stage changes. Held fixed:
- **Retrieval:** all runs use the final run's index (`runs/musique100_balanced/bge_v4_replan/index`).
  The search pool stays at 30 sentences per query variant.
- **Downstream reads:** answer extraction still reads the top 5 together (`joint_binding_k`), then
  the top 2 one at a time (`binding_max_candidates`). The answer call still gets 4 passages per step.
  So `top_k_final` 20 mainly widens which passages count as evidence for backtracking alternatives
  and proof selection.
- **LLM cache:** each run starts from a copy of the final run's cache, so identical prompts get
  identical answers and differences come only from changed evidence.

Code change made for this experiment (`registerrag/pipeline/verifier.py`): the cross-encoder is
always used with raw-logit output. BAAI rerankers default to a 0–1 sigmoid, which would break the
logit-scale constants (+0.30 binding bonus, answer-check threshold −2.0, confidence (s+10)/20).
ms-marco already outputs raw logits, so the baseline is unaffected (verified: same scores).

## Layout

```
profiles/<run>.json        full profile used for the run
runs/<run>/eval/           config.json, results.jsonl, score.json, summary.json, traces/
runs/<run>/cascade/        strict failure cascade (tools/cascade_eval.py)
runs/<run>/abstain/        abstention evaluation (tools/abstain_eval.py)
runs/<run>/*.log           eval / cascade / abstain logs
cache/<run>-qwen2.5-7b.sqlite  LLM cache after the run (replays it exactly)
results/comparison.md|json all runs side by side (tools/compare_runs.py)
run_all.ps1, run_all.log   driver script and its start/finish times
```

## Reproduce

```
cd registerrag_clean
powershell -ExecutionPolicy Bypass -File experiments\topk_reranker\run_all.ps1
python tools\compare_runs.py experiments\topk_reranker\results 00_baseline=experiments\topk_reranker\runs\00_baseline 01_k20_msmarco=experiments\topk_reranker\runs\01_k20_msmarco 02_k10_bge=experiments\topk_reranker\runs\02_k10_bge 03_k20_bge=experiments\topk_reranker\runs\03_k20_bge 04_extract10x4=experiments\topk_reranker\runs\04_extract10x4
```
Run 04 alone: `run_all.ps1 -Names 04_extract10x4`. Strict recall for any run:
`python tools\strict_recall.py <run>\eval ..\musique_100_balanced.json ..\musique_100_balanced_sentences_flat.jsonl <run>\strict`

## Result (2026-12-02)

| run | EM | F1 | abstained / answered | answered correct | accuracy of answers given | gold in context | s / q |
|---|---|---|---|---|---|---|---|
| 00_baseline (ms-marco, k=10) | **0.360** | **0.456** | 41 / 59 | **30** | 0.508 | 0.672 | 13.7 |
| 01_k20_msmarco | 0.350 | 0.445 | 45 / 55 | 28 | 0.509 | 0.668 | (cached) |
| 02_k10_bge | 0.330 | 0.438 | 44 / 56 | 28 | 0.500 | 0.685 | 28.1 |
| 03_k20_bge | 0.330 | 0.442 | 43 / 57 | 28 | 0.491 | 0.672 | 20.5 |
| 04_extract10x4 | **0.380** | **0.476** | 33 / 67 | **31** | 0.463 | 0.662 | (mostly cached) |

Runs 01-03: none beats the baseline. Top-20 and the BAAI reranker put more gold passages in the
reranked list (0.833 -> 0.877 / 0.886), but the share reaching the answer call stays ~0.67, because
answer extraction still reads only the top 5 / top 2. The extra candidates mostly move errors from
"reranking" to "selection" in the cascade. Differences are 1-3 questions out of 100.
Full tables and per-question changes: `results/comparison.md`.

`runs/_superseded/01_k20_msmarco_trace_top10`: first run of 01, made before the trace writer showed
more than 10 reranked rows (its cascade was capped at top-10). Re-run from cache: answers identical.

Run 04 (added later, same day): letting answer extraction read 10 / 4 reranked sentences instead of 5 / 2
is the first change that raises EM (0.36 -> 0.38, 4-hop 0.273 -> 0.333; +5 / -3 questions). The answer
sentence of a hop now reaches extraction for 0.782 of hops (strict) instead of 0.720. With abstention
it answers more (67 vs 59) but the extra answers are mostly wrong: accuracy of answers given drops
0.508 -> 0.463 (31 correct vs 30). A gain of 2 questions out of 100 is within noise.

Strict recall (`runs/<run>/strict/`, `tools/strict_recall.py`): a hop counts as found only if the
sentence holding that hop's answer is present, not just any sentence of its gold paragraph.
