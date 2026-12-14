# Cascade evaluation: runs\musique100_balanced\bge_v4_replan\eval

n = 100, top-m = 10

| | n | EM | Precision | Recall | F1 (from P,R) |
|---|---|---|---|---|---|
| all | 100 | 0.360 | 0.460 | 0.470 | 0.456 |
| 2-hop | 34 | 0.559 | 0.631 | 0.630 | 0.626 |
| 3-hop | 33 | 0.242 | 0.332 | 0.391 | 0.340 |
| 4-hop | 33 | 0.273 | 0.412 | 0.385 | 0.395 |

| Stage | Failures | Of (passed previous) | Conditional rate | EM=1 despite |
|---|---|---|---|---|
| retrieval | 25 | 100 | 0.25 | 3 |
| reranking | 15 | 75 | 0.2 | 5 |
| selection | 29 | 60 | 0.4833 | 8 |
| generation | 11 | 31 | 0.3548 |  |
| correct (all stages) | 20 | 100 | 0.2 | |
