# Experiment: what the cross-encoder sees as the query

Started 2026-12-02. Base: the final run `runs/musique100_balanced/bge_v4_replan`
(profile `registerrag_v4_replan`, embedding BAAI/bge-small-en-v1.5, LLM qwen2.5:7b via Ollama,
100 questions from `musique_100_balanced.json`, 2/3/4-hop = 34/33/33).

Question: when ranking the sentences for a step (e.g. R2, to find e2), does it help to give the
cross-encoder more than the step's own question, such as the parent question, or the earlier steps
and their answers?

## Runs

Fixed for all: reranker cross-encoder/ms-marco-MiniLM-L-6-v2, top 10 labelled as evidence
(`top_k_final` 10), answer extraction reads the top 5 sentences together then the top 2 one at a
time; same index, search, planner, LLM and profile as the final run; LLM cache seeded from the final
run. Only the left side of the (query, sentence) pair changes, set by `rerank_query_mode`
(`registerrag/config.py`).

Example: parent *"Who was the mayor of the capital of the province where Graft-De Rijp is?"*,
R1 *Where is Graft-De Rijp located?* -> North Holland, R2 *What is the capital of [R1]?* -> Haarlem,
R3 *Who was the mayor of [R2]?*

| run | mode | query used to rank R3's sentences |
|---|---|---|
| `00_baseline` | step (original) | `Who was the mayor of Haarlem?` |
| `01_combined` | combined | two scores added: s(`Who was the mayor of Haarlem?`, sent) + 0.5 x s(parent, sent) |
| `02_chain` | chain | `Where is Graft-De Rijp located? North Holland. What is the capital of North Holland? Haarlem. Who was the mayor of Haarlem?` |
| `03_parent_step` | parent_step | `<parent> \| Who was the mayor of Haarlem?` |
| `04_full` | full | `<parent> \| Where is Graft-De Rijp located? → North Holland \| What is the capital of North Holland? → Haarlem \| Who was the mayor of Haarlem?` |
| `05_triple` | triple (r_prev, e_prev, r) | `What is the capital of North Holland? Haarlem. Who was the mayor of it?` |
| `ref_extract10x4` | step, extraction 10 / 4 | reference only: latest ms-marco k=10 run (`experiments/topk_reranker/runs/04_extract10x4`) |

The first step (R1) has no earlier steps: chain and triple leave it unchanged; combined, parent_step
and full add the parent. A step with several inputs (e.g. a comparison) keeps the values in triple
mode instead of "it". The query actually used for every step is printed in each trace
(`**Rerank query:**`).

## Code changes (registerrag)

- `config.py`: `rerank_query_mode` (default `step` = original behaviour), `rerank_parent_weight` 0.5.
- `pipeline/verifier.py`: builds the query for the mode (`set_context`, `_mode_query`).
- `pipeline/stage2.py`: passes the parent question and the steps to the verifier per question.
- `tracing/trace.py`: writes the reranker query per step.
- Checked: with the default mode, 5 baseline questions give identical answers, supported steps and
  evidence.

## Measures

- `strict/`: hop recall at retrieved / reranked top 10 / extraction top 5 / answer call, strict
  (the sentence holding the hop's answer) and lenient (any sentence of the gold paragraph), plus
  **earlier-hop leak**: for steps after the first, how often the top-ranked sentence is the sentence an
  earlier step took its answer from. `tools/strict_recall.py`.
- `abstain/`: abstained / answered / correct, accuracy of answers given. `tools/abstain_eval.py`.
- `cascade/`, `eval/score.json`: EM, F1, failure cascade.
- `results/comparison.md|json`: all runs side by side + per-question changes vs 00_baseline.

## Layout

```
profiles/<run>.json        full profile per run
runs/<run>/eval/           config.json, results.jsonl, score.json, summary.json, traces/
runs/<run>/{cascade,abstain,strict}/ and *.log
cache/<run>-qwen2.5-7b.sqlite  LLM cache after the run (replays it exactly)
results/                   comparison.md, comparison.json
run_all.ps1, run_all.log   driver script and its start / finish times
```

## Reproduce

```
cd registerrag_clean
powershell -ExecutionPolicy Bypass -File experiments\rerank_query\run_all.ps1
python tools\compare_runs.py experiments\rerank_query\results 00_baseline=experiments\rerank_query\runs\00_baseline 01_combined=experiments\rerank_query\runs\01_combined 02_chain=experiments\rerank_query\runs\02_chain 03_parent_step=experiments\rerank_query\runs\03_parent_step 04_full=experiments\rerank_query\runs\04_full 05_triple=experiments\rerank_query\runs\05_triple ref_extract10x4=experiments\rerank_query\runs\ref_extract10x4
```

## Result (2026-12-02)

| run | EM | F1 | 2 / 3 / 4-hop EM | earlier-hop leak (top-1) | strict: answer sentence in extraction top 5 | strict: at answer call | abstained / answered | answered correct (accuracy of answers given) |
|---|---|---|---|---|---|---|---|---|
| 00_baseline (step) | **0.360** | **0.456** | 0.559 / 0.242 / 0.273 | **13.5%** | **0.744** | **0.601** | 41 / 59 | **30 (0.508)** |
| 01_combined | 0.340 | 0.424 | 0.559 / 0.242 / 0.212 | 24.2% | 0.730 | 0.580 | 41 / 59 | 27 (0.458) |
| 02_chain | 0.290 | 0.378 | 0.471 / 0.242 / 0.151 | 79.7% | 0.631 | 0.529 | 59 / 41 | 24 (0.585) |
| 03_parent_step | 0.320 | 0.412 | 0.529 / 0.212 / 0.212 | 66.4% | 0.631 | 0.532 | 51 / 49 | 23 (0.469) |
| 04_full | 0.220 | 0.316 | 0.353 / 0.121 / 0.182 | 68.8% | 0.580 | 0.478 | 64 / 36 | 15 (0.417) |
| 05_triple | 0.300 | 0.397 | 0.441 / 0.242 / 0.212 | 68.5% | 0.672 | 0.556 | 58 / 42 | 24 (0.571) |
| ref_extract10x4 (step, extraction 10/4) | 0.380 | 0.476 | 0.559 / 0.242 / 0.333 | 14.6% | 0.788 | 0.573 | 33 / 67 | 31 (0.463) |

Every context mode is worse than the plain step query. The extra context is mostly text about earlier
hops, and ms-marco-MiniLM ranks by overlap with the whole query, so for later steps the sentence an
earlier step already used rises to the top (leak 13.5% -> 24-80%) and the new hop's answer sentence
falls out of the top 5 that extraction reads. Steps then fail (more abstentions) or pick the
neighbouring wrong entity (Palmiro Togliatti -> Tolyatti, Sebastian Cabot -> John Cabot). Damage grows
with the amount of earlier-hop text: combined < parent_step ~ triple ~ chain < full. The higher
"accuracy of answers given" of chain / triple only comes from abstaining on 58-59 questions (24 correct
vs 30). Keep `rerank_query_mode = step`. Using this context properly would need a reranker trained on
it (e.g. fine-tuned on MuSiQue train triples with earlier-hop sentences as negatives).
Full tables and per-question changes: `results/comparison.md`.
