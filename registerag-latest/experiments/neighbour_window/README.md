# Experiment: show each top-k sentence together with its neighbouring sentences

Started 2026-12-03. Base: the final run `runs/musique100_balanced/bge_v4_replan`
(profile `registerrag_v4_replan`, embedding BAAI/bge-small-en-v1.5, reranker
cross-encoder/ms-marco-MiniLM-L-6-v2, top 10 SUPPORT, extraction 5 together / 2 one at a time,
LLM qwen2.5:7b via Ollama, 100 questions from `musique_100_balanced.json`, 2/3/4-hop = 34/33/33).

Question: retrieval units are sentences. If the reranker puts sentence 1 or 2 of a paragraph in the
top k, but the hop's answer is in sentence 4 or 5 of that paragraph, does it help to show the LLM the
neighbouring sentences too?

## What changes

The ranking is unchanged: the same cross-encoder and the same top 10. After reranking, each SUPPORT
sentence is replaced by a window: the sentence plus its neighbours in the same paragraph, in paragraph
order. Everything after reranking reads the window:

- answer extraction (top 5 together, then top 2 one at a time);
- the grounding check (the extracted answer must occur in the evidence text);
- the final answer call.

A SUPPORT sentence that is already inside a higher-ranked window is dropped, so text is not repeated.
As a result, the top 5 that extraction reads are 5 different windows. Window text is capped at
1500 characters, filled nearest neighbours first (MuSiQue paragraphs average 3.9 sentences, so the cap
rarely applies).

| run | `support_window` | shown for each top-10 sentence |
|---|---|---|
| `00_baseline` | 0 | the sentence only (copy of the final run) |
| `01_window1` | 1 | sentence ±1 |
| `02_window2` | 2 | sentence ±2 |
| `03_paragraph` | -1 | the whole paragraph |

Each trace has a `**Shown with neighbours:**` line per step listing what was shown with each hit.

## Code changes (registerrag)

- `config.py`: `support_window` (default 0 = original behaviour) and `support_window_max_chars` 1500.
- `pipeline/stage2.py`: `_rerank` / `_widen` / `_window` build the windows after every rerank call.
- `pipeline/register.py`: the extraction prompts' evidence cut-off (600/700/900 chars) rises to
  `support_window_max_chars` when windows are on.
- `tracing/trace.py`: writes the neighbour line.
- `tools/strict_recall.py`: in window runs, reranked / extraction / context recall count the
  neighbours shown. It also adds a what-if table: strict recall at extraction if the extraction hits
  were shown with ±1, ±2 or the whole paragraph.

## Before running: how much can windows help at most?

In the baseline, the answer sentence is missing from extraction's top 5 for 75 of 293 hops. The
cause is:

| where it is lost | hops |
|---|---|
| the right paragraph is in extraction's top 5, but not the answer sentence (windows can fix this) | 7 |
| the paragraph is only at ranks 6–10 | 14 |
| the paragraph was retrieved but not reranked into the top 10 | 21 |
| the paragraph was never retrieved | 33 |

What-if, from the baseline's own hits: strict extraction recall 0.744 would become 0.764 with ±1,
0.764 with ±2, and 0.768 with the whole paragraph. In MuSiQue the reranker usually already finds the
answer sentence when it finds its paragraph.

## Result (2026-12-03)

| run | EM | F1 | 2 / 3 / 4-hop EM | strict: answer sentence shown at extraction | strict: at answer call | all hops at answer call | abstained / answered | answered correct (accuracy of answers given) | tokens / q |
|---|---|---|---|---|---|---|---|---|---|
| 00_baseline | **0.360** | **0.456** | 0.559 / 0.242 / 0.273 | 0.744 | 0.601 | 0.30 | 41 / 59 | **30 (0.508)** | 6678 |
| 01_window1 (±1) | 0.280 | 0.372 | 0.500 / 0.182 / 0.151 | 0.782 | 0.597 | 0.30 | 38 / 62 | 21 (0.339) | 7849 |
| 02_window2 (±2) | 0.310 | 0.407 | 0.500 / 0.273 / 0.151 | 0.778 | 0.597 | 0.32 | 36 / 64 | 27 (0.422) | 8515 |
| 03_paragraph | 0.330 | 0.421 | 0.529 / 0.273 / 0.182 | **0.792** | **0.625** | **0.36** | 32 / 68 | 28 (0.412) | 9346 |

Question-level changes vs baseline:

| run | EM gained | EM lost | net |
|---|---|---|---|
| 01_window1 | 4 | 12 | −8 |
| 02_window2 | 5 | 10 | −5 |
| 03_paragraph | 6 | 9 | −3 |

Latency is not compared: the baseline was run with an empty LLM cache, while these runs reused it for
the calls that did not change.

### Reading

- **More evidence reaches the LLM.** Strict extraction recall rises from 0.744 to 0.78–0.79. This is
  above the what-if ceiling (0.768) because dropping duplicate sentences frees extraction slots for
  more distinct paragraphs. With the whole paragraph, every hop's answer sentence reaches the answer
  call for 36% of questions (baseline 30%), and fewer questions are abstained (41 → 32).
- **Answers get worse anyway.** EM falls in every run and 4-hop is hit hardest
  (0.273 → 0.15–0.18). The neighbouring sentences usually hold a second value of the same type, and
  the 7B model picks it. Examples: Henry III's coronation "1216" → "17 May 1220" (the next sentence
  is about a second coronation); Winter War → Continuation War; Palmiro Togliatti → Kuybyshev;
  1839 → 1818. An error in an early hop then carries into every later hop, which is why 4-hop
  suffers most.
- **The whole paragraph is the least bad.** ±1 is worst. A partial window often starts mid-paragraph,
  without the opening sentence that names the subject, so pronouns ("He", "It") are unresolved. The
  whole paragraph always includes that opening sentence.
- **More answers, lower accuracy.** Windows turn abstentions into answers, but mostly wrong ones
  (baseline-abstained questions now answered: 13 wrong vs 5 correct for the whole paragraph).

**Conclusion:** keep `support_window = 0`. Few answer sentences are lost inside a paragraph that
is already retrieved (7 hops). Most losses are whole paragraphs that are never retrieved or never
ranked. The extra sentences cost more in distraction than they add in recall. If windows are
revisited, the remaining levers are:
- show the paragraph only for the one-at-a-time top-2 extraction, not for the joint top-5 read;
- mark the hit sentence inside the window (e.g. `>> … <<`) so the model still focuses on it;
- keep only the paragraph's first sentence (it names the subject) instead of all neighbours.

Full tables and per-question changes: `results/comparison.md`.

## Layout

```
profiles/<run>.json            full profile per run
runs/<run>/eval/               config.json, results.jsonl, score.json, summary.json, traces/
runs/<run>/{cascade,abstain,strict}/ and *.log
cache/<run>-qwen2.5-7b.sqlite  LLM cache after the run (replays it exactly)
results/                       comparison.md, comparison.json
run_all.ps1, run_all.log       driver script and its start / finish times
```

## Reproduce

```
cd registerrag_clean
powershell -ExecutionPolicy Bypass -File experiments\neighbour_window\run_all.ps1
python tools\compare_runs.py experiments\neighbour_window\results 00_baseline=experiments\neighbour_window\runs\00_baseline 01_window1=experiments\neighbour_window\runs\01_window1 02_window2=experiments\neighbour_window\runs\02_window2 03_paragraph=experiments\neighbour_window\runs\03_paragraph
```
