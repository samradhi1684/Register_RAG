# Experiment: neighbouring sentences only as a fallback for steps with no answer

Started 2026-12-03. Follow-up to `experiments/neighbour_window`, where showing every top-10
sentence with its neighbours lowered EM: the neighbours distracted steps that were already answered
correctly.

Base: the final run `runs/musique100_balanced/bge_v4_replan` (profile `registerrag_v4_replan`,
embedding BAAI/bge-small-en-v1.5, reranker ms-marco-MiniLM-L-6-v2, top 10 SUPPORT, extraction 5
together / 2 one at a time, LLM qwen2.5:7b via Ollama, 100 questions of `musique_100_balanced.json`).

## How it works

1. Every step runs exactly as in the final run: retrieve, rerank, top 10, extract the answer from
   the sentences.
2. If the step found an answer, nothing changes. A question whose steps all found an answer is
   identical to the baseline.
3. If the step found no valid answer, extraction is run once more on the same ranked sentences,
   each SUPPORT sentence shown inside its neighbour window (±1, ±2 or the whole paragraph). A
   sentence already inside a higher-ranked window is dropped.
4. The retry is kept only if it finds an answer. Otherwise the step is restored exactly as it was
   (still missing, with the same evidence for the answer call).
5. The trace of each such step says `**Neighbour fallback:** recovered: <answer>` or `tried, no
   answer`, and lists the windows when the retry was kept.

This also applies to steps re-run by backtracking and by the replan attempt (same code path).

Code: `config.py` `support_window_fallback` (default 0 = off); `pipeline/stage2.py` `_add` (the
fallback) and `_widen` / `_window` (from the neighbour_window experiment).

| run | `support_window_fallback` |
|---|---|
| `00_baseline` | 0 (final run) |
| `01_fallback_window1` | 1 (±1 sentence) |
| `02_fallback_window2` | 2 (±2 sentences) |
| `03_fallback_paragraph` | -1 (whole paragraph) |

## Result (2026-12-03)

| run | EM | F1 | 2 / 3 / 4-hop EM | abstained / answered | answered correct / wrong | accuracy of answers given | tokens / q |
|---|---|---|---|---|---|---|---|
| 00_baseline | 0.360 | 0.456 | 0.559 / 0.242 / 0.273 | 41 / 59 | 30 / 29 | **0.508** | 6678 |
| 01_fallback_window1 | 0.390 | 0.479 | 0.559 / 0.303 / 0.303 | 34 / 66 | 35 / 31 | **0.530** | 8511 |
| 02_fallback_window2 | 0.390 | 0.488 | 0.559 / 0.333 / 0.273 | 30 / 70 | 36 / 34 | 0.514 | 8686 |
| 03_fallback_paragraph | **0.410** | **0.502** | 0.559 / 0.364 / 0.303 | 23 / 77 | **38** / 39 | 0.494 | 8766 |

Fallback activity (from the traces of the attempts actually used):

| run | steps retried (questions) | steps recovered | recovered answer matches a gold hop answer* |
|---|---|---|---|
| 01_fallback_window1 | 76 (60) | 16 | 9 |
| 02_fallback_window2 | 75 (60) | 21 | 13 |
| 03_fallback_paragraph | 73 (59) | 27 | 12 |

\* rough check: the recovered value contains, or is contained in, one of the question's gold hop
answers (normalised). List per run in `results/fallback_tally.json`.

Question-level changes vs baseline:

| run | EM gained | EM lost | net | baseline correct kept | baseline abstained → answered correct / wrong / still abstained |
|---|---|---|---|---|---|
| 01_fallback_window1 | 4 | 1 | +3 | 30 / 30 | 4 / 3 / 34 |
| 02_fallback_window2 | 4 | 1 | +3 | 30 / 30 | 5 / 6 / 30 |
| 03_fallback_paragraph | 6 | 1 | +5 | 30 / 30 | 7 / 11 / 23 |

### Reading

- **As a fallback, neighbours help.** The best result is the whole paragraph: EM 0.36 → 0.41
  (+6 / −1 questions), 3-hop 0.242 → 0.364, and abstentions 41 → 23. Every baseline-correct
  question that was fully answered stays correct, because those steps are never touched.
- **The one loss** is `2hop__422295_8311`. The baseline answered 1216 correctly although one step had
  no answer. The fallback filled that step with "17 May 1220" from the neighbouring sentence (a
  second coronation).
- **Trade-off: more answers, more of them wrong.** Accuracy of the answers given goes
  0.508 → 0.530 (±1), 0.514 (±2), 0.494 (paragraph). The paragraph run answers 18 more questions:
  8 more correct, 10 more wrong.
  - Best EM: whole paragraph.
  - Best for abstention / precision: ±1 (fewer recoveries, but more of them right).
- **Recoveries are about half right.** Of the 27 steps recovered with the whole paragraph, about 12
  match a gold hop answer. The rest are values of the right type taken from the wrong sentence.
- **Cost:** about +30% tokens per question, only on questions with a failed step.

**Recommendation:** keep `support_window = 0` (always on hurt), and use `support_window_fallback = -1`
if EM is the goal, or `1` if accuracy of answers given matters more.

Full tables: `results/comparison.md`. Latency is not compared (these runs reused the LLM cache).

## Layout

```
profiles/<run>.json            full profile per run
runs/<run>/eval/               config.json, results.jsonl, score.json, summary.json, traces/
runs/<run>/{cascade,abstain,strict}/ and *.log
cache/<run>-qwen2.5-7b.sqlite  LLM cache after the run (replays it exactly)
results/                       comparison.md, comparison.json, fallback_tally.json
run_all.ps1, run_all.log       driver script and its start / finish times
```

## Reproduce

```
cd registerrag_clean
powershell -ExecutionPolicy Bypass -File experiments\neighbour_fallback\run_all.ps1
python tools\compare_runs.py experiments\neighbour_fallback\results 00_baseline=experiments\neighbour_fallback\runs\00_baseline 01_fallback_window1=experiments\neighbour_fallback\runs\01_fallback_window1 02_fallback_window2=experiments\neighbour_fallback\runs\02_fallback_window2 03_fallback_paragraph=experiments\neighbour_fallback\runs\03_fallback_paragraph
python experiments\neighbour_fallback\fallback_tally.py
```
