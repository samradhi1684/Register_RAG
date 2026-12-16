# RegisterRAG on MuSiQue: all experiments, results and analysis

Compiled 2026-12-03. All paths are relative to `C:\workspace\phase-1\registerrag_clean\`.

## Setup

All experiments start from the same baseline and change one thing at a time.

| | |
|---|---|
| Data | `../musique_100_balanced.json`: 100 MuSiQue dev questions, 34 2-hop / 33 3-hop / 33 4-hop |
| Retrieval units | sentences (e.g. `qid__p9__s2`), from `../musique_100_balanced_sentences_flat.jsonl` |
| Index | `runs/musique100_balanced/bge_v4_replan/index` (shared by every run) |
| Embedding | BAAI/bge-small-en-v1.5; hybrid BM25 + dense, multi-query RRF, pool 30 |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2, top 10 labelled SUPPORT |
| Answer extraction | joint over the top 5 sentences, then one at a time over the top 2 |
| LLM | qwen2.5:7b via Ollama, temperature 0, SQLite cache per run (replays exactly) |
| Profile | `profiles/registerrag_v4_replan.json` (backtracking, replan on failure, self-consistency) |

### Baseline (final run)

The baseline is `runs/musique100_balanced/bge_v4_replan/`. The same run is copied as `00_baseline`
into every experiment folder.

| metric | value |
|---|---|
| EM (alias-aware, `eval/score.json`) / F1 | **0.36 / 0.456** (strict EM in `summary.json`: 0.32) |
| EM by hops 2 / 3 / 4 | 0.559 / 0.242 / 0.273 |
| doc recall | 0.92 |
| tokens / question | 6678 |

### How the metrics are measured

- **EM / F1**: alias-aware, from `eval/score.json`.
- **Abstention** (`tools/abstain_eval.py`): abstain if any step has no answer, there is no plan, the
  answer is a refusal, or there is no evidence.
  - *Accuracy of answers given* (selective accuracy) = correct / answered.
  - *Coverage* = answered / 100.
- **Strict recall** (`tools/strict_recall.py`): per gold hop, whether the sentence holding that hop's
  answer is present at each point:
  - retrieved;
  - reranked top 10;
  - **extraction** (the top 5 the answer extraction reads);
  - **context** (what the final answer call sees).

  *Lenient* recall counts any sentence of the gold paragraph. In window runs, the neighbouring
  sentences shown also count.
- **Earlier-hop leak**: for a step that depends on earlier steps, how often its top-1 reranked
  sentence is the sentence an earlier step already took its answer from.
- **Failure cascade** (`tools/cascade_eval.py`): the first stage where a question loses its gold
  evidence.
- **Per-question changes**: `tools/compare_runs.py` writes `results/comparison.md` in each experiment.

---

## 0. Where the baseline fails

**Abstention on the baseline** (`runs/musique100_balanced/bge_v4_replan/abstain/`)

| | abstained | answered | answered correct | accuracy of answers given |
|---|---|---|---|---|
| all | 41 | 59 | 30 | **0.508** |
| 2-hop | 9 | 25 | 17 | 0.680 |
| 3-hop | 16 | 17 | 6 | 0.353 |
| 4-hop | 16 | 17 | 7 | 0.412 |

- Abstention reasons (a question can have several): a step with no answer 41, no evidence 3,
  refusal 1.
- Abstaining avoids 35 wrong answers but also throws away 6 correct ones. Those 6 were answered
  correctly even though one step had no answer.

**Failure cascade**: the first stage each question fails; the rate is out of the questions that
passed the stage before.

| retrieval | reranking (top 10) | selection (into the answer call) | generation | correct through all stages |
|---|---|---|---|---|
| 25/100 | 15/75 | 29/60 (0.48) | 11/31 | 20 |

**Strict evidence recall** (293 hops whose answer sentence can be identified)

| point in the pipeline | retrieved | reranked top 10 | extraction top 5 | answer call |
|---|---|---|---|---|
| answer sentence (strict) | 0.860 | 0.795 | 0.744 | 0.601 |
| any sentence of the gold paragraph (lenient) | 0.887 | 0.816 | 0.768 | 0.638 |

- Every hop's answer sentence reaches the answer call for only 30% of questions.
- Earlier-hop leak (top-1): 13.5%.

**Observation:** evidence is lost a little at every stage, and the losses multiply across 3–4 hops.
The largest single drop is between extraction and the answer call (0.744 → 0.601), which is where
steps fail to extract an answer. The strict and lenient rows are close: when the right paragraph is
found, the answer sentence itself is usually found too.

---

## 1. Top-k and reranker model

**Folder:** `experiments/topk_reranker/`. Read `README.md`, then `results/comparison.md`.

Changes tested: rerank top 20 instead of 10; the BAAI bge-reranker-v2-m3 cross-encoder instead of
ms-marco; extraction reading the top 10 / 4 instead of 5 / 2.

| run | EM | F1 | 2 / 3 / 4-hop EM | strict: reranked | strict: extraction | strict: answer call | leak | abstained / answered | correct (accuracy) | tokens / q |
|---|---|---|---|---|---|---|---|---|---|---|
| 00_baseline (ms-marco, k=10, extraction 5/2) | 0.360 | 0.456 | 0.559 / 0.242 / 0.273 | 0.795 | 0.744 | **0.601** | 13.5% | 41 / 59 | 30 (**0.508**) | 6678 |
| 01_k20_msmarco | 0.350 | 0.445 | 0.559 / 0.212 / 0.273 | 0.826 | 0.744 | 0.601 | 12.0% | 45 / 55 | 28 (0.509) | 7044 |
| 02_k10_bge | 0.330 | 0.438 | 0.529 / 0.212 / 0.242 | 0.785 | 0.741 | 0.590 | 15.4% | 44 / 56 | 28 (0.500) | 6600 |
| 03_k20_bge | 0.330 | 0.442 | 0.529 / 0.242 / 0.212 | **0.836** | 0.730 | 0.577 | 17.2% | 43 / 57 | 28 (0.491) | 6542 |
| 04_extract10x4 (ms-marco k=10, extraction 10/4) | **0.380** | **0.476** | 0.559 / 0.242 / **0.333** | 0.788 | **0.788** | 0.573 | 14.6% | **33** / 67 | **31** (0.463) | 8348 |

**Observations**
- A larger top-k puts more answer sentences into the reranked list (0.795 → 0.826–0.836). But
  extraction still reads only the top 5, so nothing changes downstream.
- The BAAI reranker is not better than ms-marco here, and costs much more.
- Letting extraction read more (10 / 4) is the only change in this group that helps EM
  (0.36 → 0.38). It also answers more questions (abstained 41 → 33), but the extra answers are
  less often right (0.508 → 0.463).
- **The reranker is not the bottleneck.** What matters is how much of the ranked list the LLM
  actually reads.

---

## 2. What the cross-encoder sees as the query

**Folder:** `experiments/rerank_query/`. Read `README.md`, then `results/comparison.md`.

Everything is ms-marco, k=10. Only the query side of the (query, sentence) pair changes. Example
parent question: "Who was the mayor of the capital of the province where Graft-De Rijp is?" The
query used to rank R3's sentences is:

| mode | query for R3 |
|---|---|
| step (baseline) | `Who was the mayor of Haarlem?` |
| combined | step score + 0.5 × score against the parent question |
| chain | `r1 e1. r2 e2. r3` (every earlier step and its answer) |
| parent_step | `<parent> \| r3` |
| full | `<parent> \| r1 → e1 \| r2 → e2 \| r3` |
| triple | `r2 e2. <r3 with e2 written as "it">` (direct earlier step only) |

| run | EM | F1 | 2 / 3 / 4-hop EM | leak (top-1) | strict: extraction | strict: answer call | abstained / answered | correct (accuracy) |
|---|---|---|---|---|---|---|---|---|
| 00_baseline (step) | **0.360** | **0.456** | 0.559 / 0.242 / 0.273 | **13.5%** | **0.744** | **0.601** | 41 / 59 | **30 (0.508)** |
| 01_combined | 0.340 | 0.424 | 0.559 / 0.242 / 0.212 | 24.2% | 0.730 | 0.580 | 41 / 59 | 27 (0.458) |
| 02_chain | 0.290 | 0.378 | 0.471 / 0.242 / 0.151 | 79.7% | 0.631 | 0.529 | 59 / 41 | 24 (0.585) |
| 03_parent_step | 0.320 | 0.412 | 0.529 / 0.212 / 0.212 | 66.4% | 0.631 | 0.532 | 51 / 49 | 23 (0.469) |
| 04_full | 0.220 | 0.316 | 0.353 / 0.121 / 0.182 | 68.8% | 0.580 | 0.478 | 64 / 36 | 15 (0.417) |
| 05_triple | 0.300 | 0.397 | 0.441 / 0.242 / 0.212 | 68.5% | 0.672 | 0.556 | 58 / 42 | 24 (0.571) |
| ref_extract10x4 | 0.380 | 0.476 | 0.559 / 0.242 / 0.333 | 14.6% | 0.788 | 0.573 | 33 / 67 | 31 (0.463) |

**Observations**
- **Every context mode is worse than the plain step query.** The damage grows with the amount of
  earlier-hop text: combined < parent_step ≈ triple ≈ chain < full.
- **Why.** ms-marco-MiniLM was trained on short single queries. It ranks a sentence by how much of
  the *whole* query it covers, and it cannot tell which part is already answered. The sentence an
  earlier hop used ("Graft-De Rijp is in North Holland") matches most of a context-heavy query, so
  it rises to the top (leak 13.5% → 24–80%). The new hop's answer sentence drops out of the top 5
  (strict extraction 0.744 → 0.58–0.73). Steps then fail, or pick a related but wrong entity
  (Palmiro Togliatti → Tolyatti, Sebastian Cabot → John Cabot).
- **The step query already has what it needs.** It already contains the earlier answer
  ("…mayor of Haarlem"), so the extra context adds only distractors. Triple mode removes the
  entity by writing "it", which makes this worse.
- The higher accuracy of answers given in chain / triple (0.585 / 0.571) comes from abstaining on
  58–59 questions. They get fewer questions right (24 vs 30).
- **Recommendation:** keep `rerank_query_mode = step`. Using context properly would need a
  reranker trained on it, e.g. fine-tuned on MuSiQue train triples with earlier-hop sentences as
  negatives. This was excluded from these experiments.

---

## 3. Always show neighbouring sentences with the top-k

**Folder:** `experiments/neighbour_window/`. Read `README.md`, then `results/comparison.md`.

The ranking is unchanged. Each top-10 sentence is shown to answer extraction and to the answer call
together with ±1, ±2 or all other sentences of its paragraph. A sentence already inside a
higher-ranked window is dropped.

**Ceiling, from the baseline alone.** The answer sentence is missing from extraction's top 5 for 75
of 293 hops. In only 7 of those is the right paragraph in the top 5, which is the case windows can
fix. In 14 the paragraph is only at ranks 6–10, in 21 it was retrieved but not reranked into the
top 10, and in 33 it was never retrieved. What-if: strict extraction recall 0.744 → at most 0.768
with the whole paragraph.

| run | EM | F1 | 2 / 3 / 4-hop EM | strict: extraction | strict: answer call | all hops at answer call | abstained / answered | correct (accuracy) | EM gained / lost |
|---|---|---|---|---|---|---|---|---|---|
| 00_baseline | **0.360** | **0.456** | 0.559 / 0.242 / 0.273 | 0.744 | 0.601 | 0.30 | 41 / 59 | **30 (0.508)** | – |
| 01_window1 (±1) | 0.280 | 0.372 | 0.500 / 0.182 / 0.151 | 0.782 | 0.597 | 0.30 | 38 / 62 | 21 (0.339) | +4 / −12 |
| 02_window2 (±2) | 0.310 | 0.407 | 0.500 / 0.273 / 0.151 | 0.778 | 0.597 | 0.32 | 36 / 64 | 27 (0.422) | +5 / −10 |
| 03_paragraph | 0.330 | 0.421 | 0.529 / 0.273 / 0.182 | **0.792** | **0.625** | **0.36** | 32 / 68 | 28 (0.412) | +6 / −9 |

**Observations**
- More answer sentences reach the LLM (0.744 → 0.79), but EM falls in every run.
- **Why: neighbours bring rival values of the same type.**
  - Example: for "When was Henry III crowned?" the hit sentence says 1216, and the next sentence
    mentions a second coronation on 17 May 1220. The 7B model picks 1220.
  - Others: Winter War → Continuation War; 1839 → 1818.
  - A wrong early hop breaks every later hop, so 4-hop suffers most (0.273 → 0.15–0.18).
- ±1 is worst and the whole paragraph is least bad. A partial window often leaves out the
  paragraph's first sentence, which names who "He" or "It" refers to.
- **Recommendation:** keep `support_window = 0` (never always on).

---

## 4. Neighbouring sentences only as a fallback for failed steps

**Folder:** `experiments/neighbour_fallback/`. Read `README.md`, then `results/comparison.md` and
`results/fallback_tally.json`.

Each step runs as in the baseline. Only if a step finds no answer is extraction re-run once, with
its top-10 sentences shown in their neighbour windows. The retry is kept only if it finds an answer;
otherwise the step is restored exactly as it was. Steps that already found an answer are never
touched.

| run | EM | F1 | 2 / 3 / 4-hop EM | abstained / answered | correct / wrong | accuracy of answers given | EM gained / lost | tokens / q |
|---|---|---|---|---|---|---|---|---|
| 00_baseline | 0.360 | 0.456 | 0.559 / 0.242 / 0.273 | 41 / 59 | 30 / 29 | 0.508 | – | 6678 |
| 01_fallback_window1 (±1) | 0.390 | 0.479 | 0.559 / 0.303 / 0.303 | 34 / 66 | 35 / 31 | **0.530** | +4 / −1 | 8511 |
| 02_fallback_window2 (±2) | 0.390 | 0.488 | 0.559 / 0.333 / 0.273 | 30 / 70 | 36 / 34 | 0.514 | +4 / −1 | 8686 |
| 03_fallback_paragraph | **0.410** | **0.502** | 0.559 / **0.364** / 0.303 | **23** / 77 | **38** / 39 | 0.494 | **+6 / −1** | 8766 |

| run | failed steps retried (questions) | recovered | recovered value matches a gold hop answer (rough) |
|---|---|---|---|
| ±1 | 76 (60) | 16 | 9 |
| ±2 | 75 (60) | 21 | 13 |
| paragraph | 73 (59) | 27 | 12 |

**Observations**
- **Best result of all experiments: EM 0.36 → 0.41** (whole paragraph), with 3-hop
  0.242 → 0.364 and abstentions 41 → 23. All 30 baseline-correct questions stay correct.
- **Why it works where experiment 3 failed.** Neighbours are only used where the sentence-level
  view had already failed, so they can no longer distract steps that were right.
- The single loss (`2hop__422295_8311`) is the Henry III case. The baseline got 1216 right despite
  a missing step, and the fallback filled that step with "17 May 1220".
- **Trade-off.** About half of the recovered steps are right. So the gain in correct answers
  (+8 for the whole paragraph) comes with more wrong answers (+10), and accuracy of answers given
  drops slightly (0.508 → 0.494). ±1 is the precision option: EM +3, and accuracy rises to 0.530.
- **Cost:** about +30% tokens per question, only on questions with a failed step.
- **Recommendation:**
  - `support_window_fallback = -1` (whole paragraph) if EM is the goal;
  - `1` if accuracy of the answers given matters more (e.g. with abstention).

---

## 5. Predict the number of hops and plan exactly that many steps

**Folder:** `experiments/hop_count/`. Read `README.md`, then `results/hop_eval.md` and
`results/comparison.md`.

An extra LLM call predicts the hop count N, and the planner is told to return exactly N
requirements (asked once more if it does not). The oracle run gives the planner the gold count, as
an upper bound.

**How often the count is right**

| | 2-hop | 3-hop | 4-hop | all |
|---|---|---|---|---|
| baseline planner, steps = gold hops | 31/34 | 21/33 | 10/33 | **62/100** (too few 34, too many 4) |
| predicted hop count = gold | 16/34 | 15/33 | 28/33 | 59/100 (mostly one too many on 2/3-hop) |
| planner with predicted count | 16/34 | 16/33 | 25/33 | 57/100 (too few 10, too many 33) |
| planner with gold count | 34/34 | 33/33 | 30/33 | 97/100 |

The planner follows the count it is given 96–97% of the time.

| run | EM | F1 | 2 / 3 / 4-hop EM | steps planned | steps answered | questions with all steps answered | abstained / answered | correct (accuracy) | tokens / q |
|---|---|---|---|---|---|---|---|---|---|
| 00_baseline | **0.360** | **0.456** | 0.559 / 0.242 / 0.273 | 265 | 0.815 | 59 | 41 / 59 | **30 (0.508)** | 6678 |
| 01_predicted_hops | 0.300 | 0.412 | 0.471 / 0.212 / 0.212 | 323 | 0.743 | 47 | 53 / 47 | 16 (0.340) | 9424 |
| 02_oracle_hops | 0.350 | 0.452 | 0.588 / 0.242 / 0.212 | 296 | 0.764 | 54 | 46 / 54 | 28 (0.518) | 7682 |

**Observations**
- The baseline planner under-splits 4-hop questions. The predictor over-counts 2- and 3-hop
  questions, and overall it is no better than the planner alone (59 vs 62).
- Forcing the predicted count hurts (EM 0.30). **Even the gold count does not help** (0.35): on the
  38 questions the planner miscounted, EM is the same with the gold count (0.211 → 0.211).
- **Why.**
  - An under-split step merges two hops, and often still finds its answer because one sentence
    covers both.
  - Splitting fully adds steps, each slightly less likely to find an answer (0.815 → 0.764).
  - A chain breaks if any step fails, so more steps means more broken chains.
- In the baseline, EM is 0.45 when the count is right and 0.21 when it is wrong. That is because
  wrong counts are mostly on harder 4-hop questions, not because the count causes the errors.
- **Recommendation:** keep `hop_count_mode = off`. A hop prediction might still be useful as a
  trigger for replanning rather than as a constraint. This was not tested.

---

## 6. Larger candidate pool before the cross-encoder (30 → 50)

**Folder:** `experiments/candidate_pool/`. Only `top_k_multi_query` changes: the depth of each
query variant's hybrid search and the size of the fused pool the cross-encoder ranks.

| run | strict: in pool | strict: top 10 | strict: extraction | EM | F1 | 2 / 3 / 4-hop EM | abstained / answered | correct / wrong (accuracy) | gained / lost |
|---|---|---|---|---|---|---|---|---|---|
| 00_baseline (30) | 0.860 | 0.795 | 0.744 | 0.360 | 0.456 | 0.559 / 0.242 / 0.273 | 41 / 59 | 30 / 29 (0.508) | – |
| 01_pool50 (50) | **0.887** | 0.805 | 0.758 | **0.380** | **0.476** | 0.559 / 0.273 / 0.303 | 38 / 62 | **33 / 29 (0.532)** | **+2 / −0** |

**Observations**
- 8 more answer sentences enter the pool; 3 of them reach the top 10. EM +0.02 with no question
  lost, and accuracy of answers given rises as well, unlike every other "more" change.
- The remaining 11% of hops are still not in the pool at 50: they need different queries or
  units, not a deeper list.
- **Recommendation:** `top_k_multi_query = 50`.

---

## 7. Check the plan before running it (2026-12-14)

**Folder:** `experiments/plan_check/`. Read `README.md`, then `results/plan_check_tally.md` and
`results/comparison.md`. New module `registerrag/pipeline/plan_check.py` (`plan_check_enabled`).

Four rules on the planner's steps (names kept exactly, [Rk] written for every dependency, no
unnamed entity described inside a step / at least 2 steps, every step feeds the last one); on a
failure the planner is asked once more and the corrected plan is used only if it has fewer problems.

| run | EM | F1 | 2 / 3 / 4-hop EM | abstained / answered | correct / wrong (accuracy) | gained / lost | tokens / q |
|---|---|---|---|---|---|---|---|
| 00_baseline | 0.360 | 0.456 | 0.559 / 0.242 / 0.273 | 41 / 59 | 30 / 29 (0.508) | – | 6678 |
| 01_plan_check | **0.380** | **0.466** | 0.588 / 0.273 / 0.273 | 40 / 60 | 33 / 27 (**0.550**) | +3 / −1 | 7649 |

43 plans flagged; the 7B planner's correction was used for 22 of them (correct 4 → 6), the other
21 kept their first plan. Plans that pass run unchanged.

---

## Overall analysis

| experiment | best variant | EM (baseline 0.36) | verdict |
|---|---|---|---|
| 1. top-k / reranker model | extraction 10/4 | 0.38 | small gain, more wrong answers |
| 1. top-k / reranker model | k=20, BAAI | 0.33–0.35 | no gain |
| 2. context in the reranker query | combined | 0.34 (others 0.22–0.32) | hurts (earlier-hop leak) |
| 3. neighbours always shown | whole paragraph | 0.33 (±1: 0.28) | hurts (rival values distract) |
| **4. neighbours as fallback** | **whole paragraph** | **0.41** | **helps: best result** |
| 5. hop-count prediction | gold count | 0.35 (predicted 0.30) | does not help |
| 6. candidate pool 30 → 50 | 50 | 0.38 | helps, no losses, accuracy up |
| 7. plan check before running (2026-12-14) | 1 correction round | 0.38 | helps (+3 / −1), accuracy of answers given 0.508 → 0.550 |
| 8. retrieval fusion, Way A: separate BM25/dense lists, one RRF, priors as lists, pool 100 (2026-12-15) | `retrieval_fusion=rrf` | 0.36 (F1 0.461) | no EM change (+4 / −4): answer sentence in pool 0.860 → 0.925, but cross-encoder top 10 only 0.795 → 0.812 |
| 9. dataset hop count + sequential, stop at first step with no answer (2026-12-15) | `halt_on_missing` | 0.35 | observation: 34 questions stop (EM 2/34), 16 of them at step 1; every step found: 29/54 right |
| 10. extraction fixes (joint prompt v2, title grounding, 5 one-at-a-time sentences) + plan check + neighbour fallback (2026-12-15) | `joint_prompt_v2`, `binding_title_grounding`, `binding_max_candidates=5` | 0.37 fixes only; **0.40** with plan check + fallback; **0.43** same on qwen2.5:14b; **0.43** with dataset hop count + stop-on-miss (7B) | answers more often (abstained 41 → 11) but share of given answers that are right drops 0.51 → 0.44 on 7B; 14b keeps 0.50 |
| 11. parent-query fallback: whole question as one step when the answer is still incomplete (2026-12-15) | `parent_query_fallback` | 0.40 → 0.40 (7B); 0.43 → 0.41 (7B, stop-on-miss); 0.43 → 0.43 (14b) | 1–3 right of 7–15 fallback answers; turns abstentions into wrong answers |
| 12a. final answer always a short fact + minimal span (2026-12-15) | `answer_kind_force=fact`, `answer_minimal_span_enabled` | 0.40 → 0.39 | 5 answers changed, 1 lost; the targeted errors were already gone in the fixes setup |
| 12b. gold step questions instead of the planner (observation) (2026-12-15) | `gold_plan_path` | 0.40 → 0.34 | +6 / −12: more answer sentences reach the answer call (0.556 → 0.638) but EM drops; planner is not the main limit |
| 13. step answer check: LLM accept/reject per step, alternatives, else NOT FOUND (2026-12-15) | `step_answer_check` | 0.40 → 0.39 (+6 / −7) | wrong answers 50 → 17, given-answer accuracy 0.44 → 0.65, abstained 11 → 51; 2× LLM requests |
| 14. full-question fallback ported from query_fallback_bundle (2026-12-15) | `full_query_fallback_enabled` | 0.40 → 0.40 (+2 / −2) | fired 57/100; gold in answer context 0.642 → 0.767 but no EM gain |

1. **The bottleneck is per-step answer extraction, not ranking or planning.**
   - Stronger rerankers, deeper top-k, query context and correct hop counts all leave EM flat or
     lower.
   - The two changes that help (wider extraction, fallback windows) both give a failing step more
     text to read.
2. **More text helps only where the step has already failed.** Extra text given to every step
   (neighbour windows, query context) distracts the 7B model. It picks a rival value of the same
   type, or an earlier hop's sentence. The same text used only for failed steps (experiment 4)
   recovers answers without breaking correct ones.
3. **Errors compound across hops.** 4-hop EM moves the most in every experiment. One wrong step
   corrupts every later step, so a change that slightly raises or lowers per-step reliability
   shows up strongly on long chains.
4. **Coverage vs accuracy of answers given.**
   - Every change that answers more questions also raises the share of wrong answers.
   - Report EM together with abstained / answered / correct, not EM alone.
   - The ±1 fallback is the only variant that improves both EM (0.39) and the accuracy of answers
     given (0.530).
5. **The remaining loss is mostly retrieval.**
   - 33 of the 75 hops whose answer sentence misses extraction were never retrieved, and 21 were
     retrieved but not reranked into the top 10.
   - Fixing that needs better first-stage search or query formulation, not more context at
     extraction time.

### Recommended configuration (from these experiments)

| setting | value |
|---|---|
| `rerank_query_mode` | `step` |
| `top_k_final` | 10 (ms-marco) |
| `support_window` | 0 |
| `support_window_fallback` | **-1** (best EM, 0.41) or **1** (best accuracy of answers given, 0.530) |
| `hop_count_mode` | `off` |
| `top_k_multi_query` | **50** (candidate pool; not yet tested together with the fallback) |
| optional | extraction 10/4 (+0.02 EM alone). Not yet tested together with the fallback. |

### Not yet tested (possible next steps)

- The neighbour fallback combined with extraction 10/4.
- Fallback window variants: mark the hit sentence inside the window, or add only the paragraph's
  first sentence.
- Hop prediction used only as a replan trigger.
- A cross-encoder fine-tuned on MuSiQue triples (excluded so far).
- All results are on 100 questions. A difference of 2–3 EM points is 2–3 questions, so the larger
  dev set would be needed to confirm the fallback gain.

---

## Results folders

| what | folder |
|---|---|
| Final / baseline run | `runs/musique100_balanced/bge_v4_replan/` (`eval/`, `cascade/`, `abstain/`, `index/`) |
| 1. Top-k and reranker | `experiments/topk_reranker/` |
| 2. Reranker query modes | `experiments/rerank_query/` |
| 3. Neighbour windows (always) | `experiments/neighbour_window/` |
| 4. Neighbour fallback | `experiments/neighbour_fallback/` |
| 5. Hop-count prediction | `experiments/hop_count/` |
| 6. Candidate pool 30 → 50 | `experiments/candidate_pool/` |
| 7. Plan check before running | `experiments/plan_check/` |
| 8. Retrieval fusion (Way A / B) | `experiments/fusion/` |
| 9. Sequential solving, dataset hop count | `experiments/sequential/` |
| 10. Extraction fixes (+14b) | `experiments/extraction_fixes/` |
| 12b. Gold step questions | `experiments/gold_plan/` |
| Evaluation tools | `tools/abstain_eval.py`, `tools/strict_recall.py`, `tools/cascade_eval.py`, `tools/compare_runs.py` |
| Zip of the final run | `C:\workspace\phase-1\final_run_bge_v4_replan.zip` |

Every experiment folder has the same layout:

```
README.md                      setup, runs, result table, reading
profiles/<run>.json            full profile per run
runs/<run>/eval/               config.json, results.jsonl, score.json, summary.json, traces/<qid>.md
runs/<run>/cascade/            failure cascade
runs/<run>/abstain/            abstention rows and summary
runs/<run>/strict/             strict / lenient recall, leak, what-if
runs/<run>/*.log               logs
cache/<run>-qwen2.5-7b.sqlite  LLM cache (replays the run exactly)
results/comparison.md|json     all runs side by side + per-question changes vs 00_baseline
run_all.ps1, run_all.log       driver script and timings
```

Code options added to `registerrag/config.py` during these experiments. All default to the
original behaviour.

| option | what it controls |
|---|---|
| `rerank_query_mode`, `rerank_parent_weight` | query side of the cross-encoder pair |
| `support_window`, `support_window_max_chars` | neighbour windows, always on |
| `support_window_fallback` | neighbour windows only for steps with no answer |
| `hop_count_mode`, `hop_oracle_path` | hop-count prediction / gold count for the planner |
| `retrieval_fusion`, `fusion_list_depth`, `fusion_rrf_k`, `fusion_pool_k`, `fusion_score_lambda` | retrieval ranking stack (`pipeline/fusion_retriever.py`); `legacy` = original |
