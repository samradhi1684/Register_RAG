# Experiment 12: gold step questions instead of the planner (observation, 2026-12-15)

Question: how much would a perfect planner give? The 0.40 setup (`extraction_fixes` 02: extraction fixes +
plan check + paragraph fallback, qwen2.5:7b) is run with MuSiQue's own step questions in place of the planner.

- Switch: `gold_plan_path` (`config.py`, '' = off); `stage2.py` `_gold_plan`. Plan check is skipped when it is used.
- `gold_plans.json`: built from `question_decomposition`; `#k` -> `[Rk]`; Wikidata steps `X >> rel` ->
  "What is the rel of X?"; every step has answer type "fact". Same plan on the second (replan) attempt.
- Uses gold information: observation only, not a valid score.

## Results (`results/comparison.md`)

| Run | EM / F1 | 2 / 3 / 4-hop EM | Abstained | Given answers right | Answer sentence: retrieved / top 10 / extraction / context |
|---|---|---|---|---|---|
| 00_baseline | 0.36 / 0.456 | 0.56 / 0.24 / 0.27 | 41 | 30/59 | 0.860 / 0.795 / 0.744 / 0.601 |
| 00_fixes_all (planner) | 0.40 / 0.481 | 0.56 / 0.36 / 0.27 | 11 | 39/89 | 0.823 / 0.816 / 0.771 / 0.556 |
| 01_gold_plan | **0.34 / 0.436** | 0.44 / 0.30 / 0.27 | 20 | 30/80 | 0.874 / 0.829 / 0.799 / 0.638 |

Gold plan vs planner: +6 / −12 questions.

## Findings
- With gold steps the answer sentence reaches the answer call more often (context 0.556 -> 0.638), yet EM drops.
  The steps are not what limits accuracy now: extraction and the answer call do not convert the evidence.
- 10 of the 12 losses have Wikidata-style gold steps; several losses are the right sentence with the wrong span
  ("74th in the Top 200 …", "7,531 people", "1973" for "1970s") or a different entity from the same passage.
- Some gold steps are fragments ("number of episodes in [R1] season 5"), and all have type "fact", which weakens
  the extraction type check: the gold plan is not a clean ceiling, but it shows no large planner gap.
