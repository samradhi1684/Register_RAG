# Experiment: check the plan before running it

Started 2026-12-14. Base: the final run `runs/musique100_balanced/bge_v4_replan` (profile
`registerrag_v4_replan`, bge-small-en-v1.5, ms-marco-MiniLM-L-6-v2 top 10, extraction 5/2,
qwen2.5:7b, 100 questions of `musique_100_balanced.json`). EM 0.36 / F1 0.456.

Question: reading the 64 wrong answers of the baseline, about 28 go wrong first in the
planner's steps (hops merged into one step, a name from the question changed, a dependent step
that never writes [Rk], steps whose answers nobody uses). If those plans are caught before
retrieval and the planner is asked once more, do more questions come out right?

## What changes

New module `registerrag/pipeline/plan_check.py`, switched on by `plan_check_enabled`
(default off: every older profile runs exactly as before). Right after the planner
(`stage2._run_once`), the plan is checked by four deterministic rules (no LLM call):

| rule | the plan fails when | baseline example |
|---|---|---|
| `entity` | a name the question writes (quoted title, capitalised name) is not written exactly in any step | "Daihatsu Boon" -> "Daihatsu Brio"; "Birds of a Feather" -> "Birds of Feather" |
| `placeholder` | a step depends on Rk but never writes [Rk] (or writes [Rk] without depending on it) | "What body of water is by the city where Erwin Speckler died?" depends on R1 = Hamburg, so Hamburg never reaches reranking / extraction |
| `merged` | a step describes an unnamed entity after a preposition ("by the city where …", "in the state where …"), or the plan has fewer than `plan_check_min_steps` (2) steps | "How many episodes are in season 5 of the series The Bag or the Bat?" (one step; the series, Ray Donovan, is never looked up) |
| `connected` | more than one step's answer is unused (the plan does not end in one step), or a root step names nothing from the question | "When was the first black mayor elected in the headquarters city of Fireball …?" + an unused "What is the headquarters city …?" |

If any rule fails, one more planner call gets the question, the rejected plan and the list of
problems (a fresh request with the planner's inside-out rules and examples; a follow-up turn
was tried first and the 7B model just repeated its plan). The corrected plan is used only if
it has **fewer** problems; otherwise the first plan runs. One round (`plan_check_max_retries`).
The check also runs inside the replan_on_failure second attempt.

| run | profile change |
|---|---|
| `00_baseline` | none (final run, copied) |
| `01_plan_check` | `plan_check_enabled: true`, `plan_check_min_steps: 2`, `plan_check_max_retries: 1` |

Code touched: `pipeline/plan_check.py` (new), `config.py` (4 options), `pipeline/stage2.py`
(call after the planner), `models.py` (`plan_check` field in results.jsonl), `tracing/trace.py`
("Plan Check" section in each trace).

## Offline check (before the run, no LLM)

`offline_check.py` runs the rules on the 100 plans the baseline already made
(`offline_check.md` lists every flagged plan and its problems):

| baseline plans | questions | EM correct | EM |
|---|---|---|---|
| flagged | 43 | 10 | 0.233 |
| not flagged | 57 | 26 | 0.456 |

So the rules pick out the weak plans; whether the planner can fix them is what the run measures.

## Result (2026-12-14, run 16:53–17:01)

| run | EM | F1 | 2 / 3 / 4-hop EM | abstained / answered | correct / wrong (accuracy of answers given) | gained / lost | tokens / q |
|---|---|---|---|---|---|---|---|
| 00_baseline | 0.360 | 0.456 | 0.559 / 0.242 / 0.273 | 41 / 59 | 30 / 29 (0.508) | – | 6678 |
| 01_plan_check | **0.380** | **0.466** | 0.588 / 0.273 / 0.273 | 40 / 60 | **33 / 27 (0.550)** | **+3 / −1** | 7649 |

Strict recall (share of the 293 gold hops whose answer sentence is present):

| run | retrieved | reranked top 10 | extraction top 5 | answer call | all hops at answer call (questions) |
|---|---|---|---|---|---|
| 00_baseline | 0.860 | 0.795 | 0.744 | 0.601 | 30 |
| 01_plan_check | 0.864 | 0.805 | 0.761 | 0.618 | 33 |

Failure cascade (first stage each question fails): retrieval 25 → 23, reranking 15 → 11,
correct through every stage 20 → 24.

What the check did (`results/plan_check_tally.md`; for questions answered by the
replan_on_failure attempt, that attempt's check is the one counted):

| plan | questions | baseline EM correct | plan-check EM correct |
|---|---|---|---|
| passed the check | 57 | 26 | 26 |
| flagged, corrected plan had no fewer problems -> first plan kept | 21 | 6 | 6 |
| flagged, corrected plan used | 22 | 4 | **6** |
| all | 100 | 36 | 38 |

Rules failed: connected 19, placeholder 19, merged 11, entity 10 (a plan can fail several).

Questions that changed:
- **gained** `2hop__153532_45326`: one-step plan "How many episodes are in season 5 of the series The
  Bag or the Bat?" -> "What is the series The Bag or the Bat is part of?" / "How many episodes are
  in season 5 of [R1]?". '16 episodes' -> '12'.
- **gained** `3hop1__129675_39743_24526`: "Richmond" was dropped from the plan; the corrected plan
  adds a step for the region where Richmond is. '76.5 °F' -> 'upper 40s–lower 50s °F'.
- **gained** `4hop1__178366_229349_66759_75165`: R1 asked about "the author of the short story
  featuring the author of This Is My God" before that author was known; the corrected plan finds
  the author first and uses [R1]. '33 million' -> '1,335,907'.
- **lost** `4hop3__827497_354093_254885_76356`: the corrected plan anchored on "El Valle" (as asked)
  but lost the bay step; 'Ferdinand de Lesseps' -> 'Balboa'.

### Reading

- **The check is safe where it does nothing.** Plans that pass run exactly as before (26 of 26
  correct kept: the LLM cache replays them), so every change comes from the 43 flagged plans.
- **It helps, but only part of the flagged plans get fixed.** For 21 of 43 flagged plans the
  7B planner's correction was not better, and the first plan ran. Of the 22 corrected plans used,
  correct answers went 4 -> 6. Flagged plans remain weak (12 of 43 correct vs 26 of 57).
- **More hops reach the answer call** (strict 0.601 -> 0.618, all hops present 30 -> 33 questions),
  and answers given are more often right (0.508 -> 0.550), unlike most "more" changes so far.
- **Cost:** +1 LLM request and +14% tokens per question on average (only flagged plans pay).
  Latency is not comparable (unchanged questions replayed from the cache).
- 100 questions: +3 / −1 is 2 questions net; the larger dev set is needed to confirm it.

**Recommendation:** keep `plan_check_enabled` on (with `plan_check_min_steps: 2` for MuSiQue).
Next: more than one correction round, or a stronger model only for the correction call, for the
21 flagged plans the 7B planner could not fix; and skip running a step whose dependency is
missing (it currently binds junk).

## Layout

```
offline_check.py, offline_check.md   rules on the baseline's plans, no LLM
plan_check_tally.py                  per-question effect of the check vs 00_baseline
profiles/<run>.json                  full profile per run
runs/<run>/eval/                     config.json, results.jsonl (with plan_check), score.json, summary.json, traces/
runs/<run>/{cascade,abstain,strict}/ and *.log
cache/<run>-qwen2.5-7b.sqlite        LLM cache after the run (seeded from the final run's cache)
results/                             comparison.md|json, plan_check_tally.md
run_all.ps1, run_all.log             driver script and its start / finish times
```

## Reproduce

```
cd registerrag_clean
python experiments\plan_check\offline_check.py runs\musique100_balanced\bge_v4_replan experiments\plan_check\offline_check.md
powershell -ExecutionPolicy Bypass -File experiments\plan_check\run_all.ps1
python tools\compare_runs.py experiments\plan_check\results 00_baseline=experiments\plan_check\runs\00_baseline 01_plan_check=experiments\plan_check\runs\01_plan_check
python experiments\plan_check\plan_check_tally.py experiments\plan_check\runs\00_baseline experiments\plan_check\runs\01_plan_check experiments\plan_check\results\plan_check_tally.md
```
