# Experiment: predict the number of hops, plan exactly that many steps

Started 2026-12-03. Base: the final run `runs/musique100_balanced/bge_v4_replan` (profile
`registerrag_v4_replan`, bge-small-en-v1.5, ms-marco-MiniLM-L-6-v2 top 10, extraction 5/2,
qwen2.5:7b, 100 questions of `musique_100_balanced.json`, 2/3/4-hop = 34/33/33).

Question: does the planner produce the right number of requirements (sub-queries)? If we first
predict the hop count and tell the planner to produce exactly that many, does it help?

## Runs

| run | `hop_count_mode` | what the planner is told |
|---|---|---|
| `00_baseline` | off | nothing (final run) |
| `01_predicted_hops` | predict | one LLM call (qwen2.5:7b, few-shot prompt with invented examples) predicts the hop count N; the planner is asked for exactly N requirements |
| `02_oracle_hops` | oracle | the gold hop count (`len(question_decomposition)`, file `gold_hops.json`): an upper bound for "knowing the hop count" |

If the planner returns a different number, it is asked once more ("You returned k requirements, but
this question needs exactly N"). This also applies to the replan attempt. Everything else is
unchanged.

Code (registerrag):
- `config.py`: `hop_count_mode` (default "off") and `hop_oracle_path`.
- `pipeline/compiler.py`: `HOP_PROMPT`, `predict_hops`, and the hop instruction and retry in
  `compile_requirements`.
- `pipeline/stage2.py`: `_hop_target`.
- `models.py`: `QuestionResult.hop_target`, written to results.jsonl.

Analysis: `hop_eval.py` writes `results/hop_eval.md|json`. The usual comparison is in
`results/comparison.md`.

## Result (2026-12-03)

### 1. How often the hop count is right

| | 2-hop | 3-hop | 4-hop | all |
|---|---|---|---|---|
| baseline planner: steps = gold hops | 31/34 | 21/33 | 10/33 | **62/100** (too few 34, too many 4) |
| predicted hop count = gold | 16/34 | 15/33 | 28/33 | **59/100** |
| predicted run, planner steps = gold | 16/34 | 16/33 | 25/33 | 57/100 (too few 10, too many 33) |
| oracle run, planner steps = gold | 34/34 | 33/33 | 30/33 | 97/100 |

Predicted vs gold hops:

| gold \ predicted | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| 2 | 1 | 16 | 16 | 1 |
| 3 | | 1 | 15 | 17 |
| 4 | | | 5 | 28 |

- The baseline planner under-splits: most 4-hop questions get 3 steps, and some get 2.
- The predictor over-counts by one: about half of the 2-hop and 3-hop questions are predicted one
  hop too many. It is right for 4-hop because it rarely predicts fewer than 4. Overall it is no
  better than the planner on its own (59 vs 62).
- The planner follows the target almost always (96–97%).

### 2. Does it help the answers?

| run | EM | F1 | 2 / 3 / 4-hop EM | steps planned | steps with an answer | all steps answered (q) | abstained / answered | answered correct (accuracy) | tokens / q |
|---|---|---|---|---|---|---|---|---|---|
| 00_baseline | **0.360** | **0.456** | 0.559 / 0.242 / 0.273 | 265 | 216 (0.815) | 59 | 41 / 59 | **30 (0.508)** | 6678 |
| 01_predicted_hops | 0.300 | 0.412 | 0.471 / 0.212 / 0.212 | 323 | 240 (0.743) | 47 | 53 / 47 | 16 (0.340) | 9424 |
| 02_oracle_hops | 0.350 | 0.452 | 0.588 / 0.242 / 0.212 | 296 | 226 (0.764) | 54 | 46 / 54 | 28 (0.518) | 7682 |

Question-level vs baseline: predicted +4 / −10; oracle +5 / −6.

### Reading

- **Predicting the count hurts** (EM 0.36 → 0.30). The predictor adds a step to many 2- and 3-hop
  questions. Those extra steps are restatements or splits that do not exist in the text, so they
  fail to find an answer. The question is then abstained (53 vs 41) or answered from a bad chain.
- **Even the exact gold count does not help** (EM 0.35, 4-hop 0.273 → 0.212). The 38 questions
  where the baseline planner got the count wrong have the same EM with the gold count
  (0.211 → 0.211).
- **Why the right count does not help.** When the planner under-splits, it merges two hops into
  one step. That merged step often still finds its answer, because one sentence covers both hops
  (e.g. "the capital of the province where X is"). Forcing the full split gives more steps, each a
  little less likely to be answered (step answer rate 0.815 → 0.764). A chain fails if any step
  fails, so more steps means more chains break.
- **Correlation is not cause.** In the baseline, EM is 0.45 when the count is right and 0.21 when
  it is wrong. But the wrong counts are mostly on 4-hop questions, which are harder anyway.
  Correcting the count does not raise their EM.

**Conclusion:** keep `hop_count_mode = off`. The number of steps is not what limits accuracy. What
limits it is whether each step finds its answer (retrieval and extraction per step). A hop count
could still be useful as a signal rather than a constraint, e.g. to flag a question as "probably 4
hops" when the planner made only 2 steps and trigger the replan attempt. That has not been tested.

## Layout

```
gold_hops.json                 {question id: gold hop count}
hop_eval.py                    hop-count analysis -> results/hop_eval.md|json
profiles/<run>.json            full profile per run
runs/<run>/eval/               config.json, results.jsonl (with hop_target), score.json, traces/
runs/<run>/{cascade,abstain,strict}/ and *.log
cache/<run>-qwen2.5-7b.sqlite  LLM cache after the run
results/                       comparison.md|json, hop_eval.md|json
run_all.ps1, run_all.log       driver script and its start / finish times
```

## Reproduce

```
cd registerrag_clean
powershell -ExecutionPolicy Bypass -File experiments\hop_count\run_all.ps1
python tools\compare_runs.py experiments\hop_count\results 00_baseline=experiments\hop_count\runs\00_baseline 01_predicted_hops=experiments\hop_count\runs\01_predicted_hops 02_oracle_hops=experiments\hop_count\runs\02_oracle_hops
python experiments\hop_count\hop_eval.py
```
