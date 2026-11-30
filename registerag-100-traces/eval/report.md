# Report: runs\musique100\jointfirst_cap2_nogap\eval (musique, n=100)

## Answer quality and retrieval

| n | EM | F1 | LLM judge | Yes/no acc | Doc recall@10 | Pool recall |
|---|---|---|---|---|---|---|
| 100 | 0.350 | 0.453 | 0.450 | – | 0.815 | 0.882 |

## Cost

| Latency mean (s) | Latency p95 (s) | Total time (min) | LLM calls / q (pipeline count) | LLM requests / q (measured) | Prompt tokens / q | Completion tokens / q | Total tokens / q | Total tokens (run) |
|---|---|---|---|---|---|---|---|---|
| 8.9 | 12.1 | 14.9 | 2.2 | 11.3 | 3762 | 220 | 3982 | 398,205 |

## By question type

| Type | n | EM | F1 | Judge | Doc recall@10 |
|---|---|---|---|---|---|
| 2hop | 33 | 0.606 | 0.667 | 0.636 | 0.894 |
| 3hop | 33 | 0.242 | 0.382 | 0.455 | 0.818 |
| 4hop | 34 | 0.206 | 0.313 | 0.265 | 0.735 |

## Where it fails (wrong answers only)

| Correct (F1≥0.5) | Answer form only* | **Failures** | Retrieval | Reranking | Generation: step not found | Generation: wrong value |
|---|---|---|---|---|---|---|
| 46 | 2 | **52** | 23 (44%) | 9 (17%) | 15 (29%) | 5 (10%) |

*F1 < 0.5 but judged correct (right fact, other wording); not counted as a failure.
Per-question rows: failures.csv
