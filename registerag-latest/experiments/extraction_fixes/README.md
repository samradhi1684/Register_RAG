# Experiment 10: extraction fixes (2026-12-15)

Goal: stop first steps coming back empty when the answer sentence is already in the top 5
(diagnosed by replaying 11 first-step failures, see `experiments/sequential/`).

## What changed (all switches, off by default)

| Switch | File | Effect |
|---|---|---|
| `joint_prompt_v2` | `registerrag/pipeline/register.py` (`_llm_extract_joint`) | Joint extraction prompt shows article titles, gives paraphrase examples ("a novel by X" → author, "Y (X)" → X played Y …), allows the article itself as the answer, asks for `{"passage": n, "answer": ...}` |
| `binding_title_grounding` | `register.py` (`_try_joint`) | An answer that appears only in a passage's article title counts as grounded |
| `binding_max_candidates = 5` | profile | One-at-a-time extraction tries the top 5 sentences instead of 2 |

## Runs (100 MuSiQue questions, `runs/`)

| Run | Profile | Model |
|---|---|---|
| 00_baseline | copy of the 0.36 run | qwen2.5:7b |
| 01_fixes | baseline + the 3 fixes | qwen2.5:7b |
| 02_fixes_all | 01 + plan check + neighbour fallback (whole paragraph on failed steps) | qwen2.5:7b |
| 02_fixes_all-qwen2.5-14b | same as 02 | qwen2.5:14b (all LLM calls) |
| 00_sequential_nofix | copy of experiment 9 (dataset hop count + stop on miss) | qwen2.5:7b |
| 03_fixes_all_sequential | 02 + dataset hop count + stop on miss | qwen2.5:7b |

## Results (full tables: `results/comparison.md`)

| Run | EM | F1 | Gained / lost vs baseline | Abstained | Given answers right | LLM req / q | Latency s / q |
|---|---|---|---|---|---|---|---|
| 00_baseline | 0.36 | 0.456 | – | 41 | 30/59 (0.51) | 18.0 | 13.7 |
| 01_fixes | 0.37 | 0.456 | +7 / −6 | 22 | 34/78 (0.44) | 15.6 | 3.9* |
| 02_fixes_all | 0.40 | 0.481 | +11 / −7 | 11 | 39/89 (0.44) | 18.6 | 7.3* |
| 02_fixes_all 14b | **0.43** | **0.531** | +15 / −8 | 20 | 40/80 (0.50) | 25.1 | 19.9 |
| 00_sequential_nofix | 0.35 | 0.438 | +5 / −6 | 46 | 29/54 (0.54) | 16.9 | 3.0* |
| 03_fixes_all_sequential | **0.43** | 0.516 | +13 / −6 | 11 | 40/89 (0.45) | 19.7 | 13.8 |

*Latency is lower where the run replayed cached LLM calls from a seeded cache; not comparable.

Stop-on-miss: questions stopped early 34 → 5; stopped at step 1 16 → 1.

## Findings
- The fixes do what they were built for: early stops drop from 34 to 5, and abstentions from 41 to 11.
- But the extra answers are mostly wrong: answered-wrong rises 29 → 44–50 on 7B. The pipeline now commits
  to an answer for a step where it used to say NOT FOUND, and a wrong step answer then carries forward.
- Fixes 1–3 alone are neutral on EM (+1 net). The gain at 0.40 comes with plan check + neighbour fallback.
- Same 6 baseline questions are lost in most variants (Berrien County, Palmiro Togliatti, January 2015,
  GDR, Francisco Guterres, Milwaukee Deep): wrong intermediate answers now accepted.
- 14b: best EM/F1 (0.43 / 0.531), 4-hop EM 0.27 → 0.33, and it keeps given-answer accuracy at 0.50.
  Costs ~1.4× the LLM requests and tokens, and ~20 s per question.

## Reproduce
```
powershell experiments\extraction_fixes\run_all.ps1 -Names 01_fixes,02_fixes_all,03_fixes_all_sequential
powershell experiments\extraction_fixes\run_all.ps1 -Names 02_fixes_all -Model "qwen2.5:14b"
```

## Parent-query fallback (runs 04, 05, 04 on 14b)

Switch `parent_query_fallback` (`stage2.py`, `_parent_fallback`). Only when the final answer is still incomplete
(a step found no answer, or the answer is a refusal, after the second attempt), the whole question is run as one
step: retrieval -> cross-encoder -> extraction (+ whole-paragraph fallback) -> answer call. A found answer replaces
the old one; otherwise nothing changes. Recorded per question as `parent_fallback` in `results.jsonl` and as a
"Parent-Query Fallback" section in the trace. Profiles 04/05 = 02/03 + the switch; caches seeded from 02/03.

| Run | EM / F1 without → with fallback | Fallback ran | Gave an answer | Answer right | Gained / lost |
|---|---|---|---|---|---|
| 04_parent_fallback (7B) | 0.40 / 0.481 → 0.40 / 0.481 | 11 | 8 | 1 | 0 / 0 |
| 05_parent_fallback_sequential (7B) | 0.43 / 0.516 → 0.41 / 0.501 | 11 | 7 | 1 | 0 / 2 |
| 04_parent_fallback (14b) | 0.43 / 0.531 → 0.43 / 0.530 | 20 | 15 | 3 | 1 / 1 |

Finding: one search for the whole multi-hop question mostly finds the first hop's article, so the fallback
answers with a first-hop fact (e.g. "Ankara" for a municipality question). It turns abstentions into wrong
answers (7B: abstained 11 → 3, answered wrong 50 → 57) and does not raise EM. Not recommended as is.

## Step answer check (run 07, 2026-12-15)

Switch `step_answer_check` (`stage2.py`, `_check_step`). After each step finds an answer, one LLM call
(ACCEPT/REJECT) checks it: right kind of value for the step, stated for that entity in its source passage. If
rejected, up to 3 alternative answers of the step are checked; the first accepted one is kept; if none, the step
becomes NOT FOUND (backtracking and the second attempt then run). Per-step log in `results.jsonl` (`step_checks`)
and a "Step Answer Checks" table in each trace. Profile 07 = 02 + the switch.

| | 02_fixes_all | 07_step_check |
|---|---|---|
| EM / F1 | 0.40 / 0.481 | 0.39 / 0.478 (+6 / −7) |
| Abstained / answered | 11 / 89 | 51 / 49 |
| Answered right / wrong | 39 / 50 | 32 / **17** |
| Given answers right | 0.44 | **0.65** |
| LLM requests / q | 18.6 | 37.7 |

Steps checked 252, rejected 81 (alternative accepted 25, NOT FOUND 56).
Gained: Berrien County, Milwaukee Deep, Claudia Wells, Richland County, Francisco Guterres, 15th century.
Lost: the 7B checker also rejects correct answers and accepts wrong alternatives ("12" rejected, "16" accepted;
"Ali" -> "Zayd ibn Harithah"; "Switzerland" -> "Liechtenstein").
Finding: EM unchanged, but wrong answers drop 50 -> 17; useful as an abstention signal, too noisy to swap answers.

## Full-question fallback ported from query_fallback_bundle (run 08, 2026-12-15)

Switch `full_query_fallback_enabled` (+ `_threshold` 0.7, `_k` 10, `full_query_max_units` 30), same logic as the
bundle: if the final step has no answer or confidence < 0.7, the whole question is also searched and reranked
(no extraction) and the answer call sees proof + the question's top 10 passages + every step's passages (cap 30);
step answers stay in the prompt. Code: `stage2.py` (before the answer call), `generator.py` (`combined_units`).
Logged as `full_query` in `results.jsonl` and a "Full-question fallback" trace section. Profile 08 = 02 + the switch.

| | 02_fixes_all | 08_full_query_fallback |
|---|---|---|
| EM / F1 | 0.40 / 0.481 | 0.40 / 0.482 (+2 / −2) |
| 2 / 3 / 4-hop EM | 0.56 / 0.36 / 0.27 | 0.59 / 0.36 / 0.24 |
| Gold passage in answer context | 0.642 | 0.767 |
| Sentences in answer context | 3.2 | 9.9 |
| Answered right / wrong | 39 / 50 | 37 / 52 |

Fired on 57/100; 14 answers changed. Gained: Malko Tarnovo Municipality, 1990. Lost: 7,531 -> Tucson,
"First Sunday in April" -> "First Sunday April". Finding: the answer call now sees the gold evidence much more
often, but the 7B answer call does not turn it into more correct answers; EM unchanged (bundle: 0.41 -> 0.43 on
its own setup, also within noise).
