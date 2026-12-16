# Sequential solving with the dataset hop count — 2026-12-15 (observation run)

Setup = final setup + `hop_count_mode: oracle` (planner asked for exactly the 2/3/4 steps given by the
question's type, as experiments/hop_count 02_oracle_hops) + **`halt_on_missing: true`**: steps run
strictly in plan order; once a step finds no answer, every later step is not searched (backtracking may
still recover the missing step, then the skipped steps continue in order). The final answer call still
runs on what was found. Code: `registerrag/pipeline/stage2.py` (`halt_on_missing`, off by default);
skipped steps are listed in results.jsonl (`skipped_steps`) and marked "Not searched" in the traces.

## Results (100 questions)

| | 00_baseline | 02_oracle_hops (no halt) | 01_oracle_hops_sequential |
|---|---|---|---|
| EM / F1 | 0.360 / 0.456 | 0.350 / 0.452 | 0.350 / 0.438 |
| EM 2 / 3 / 4-hop | 0.559 / 0.242 / 0.273 | 0.588 / 0.242 / 0.212 | 0.588 / 0.242 / 0.212 |
| Answered: correct / wrong (abstained) | 30 / 29 (41) | 28 / 26 (46) | 29 / 25 (46) |
| Accuracy of answers given | 0.508 | 0.518 | 0.537 |
| Latency / q | 13.7 s | 12.9 s | 3.0 s |

Planner step count = dataset hop count for 97 / 100 questions.

## Where questions stop

| | questions | EM |
|---|---|---|
| Stopped early (a step found nothing) | 34 | 2 |
| Every step searched | 66 | 33 |
| … every step found an answer | 54 | 29 (0.54) |
| … last step found nothing | 12 | 4 |

Stopped at: 2-hop 4/34 (all at step 1); 3-hop 14/33 (7 at step 1, 7 at step 2);
4-hop 16/33 (5 at step 1, 7 at step 2, 4 at step 3). **16 questions stop at step 1**, which depends on
nothing: in 11 of them the hop-1 answer sentence was among the top 5 sentences extraction read
(e.g. "Who played Alex P. Keaton in Family Ties?" — "…Young Republican Alex (Michael J. Fox)…" was rank 3);
the other 5 have a merged or reworded first step.

Even when every step found an answer, only 29 of 54 are right: wrong intermediate answers pass on.
