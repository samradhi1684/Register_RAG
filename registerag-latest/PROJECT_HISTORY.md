# RegisterRAG: project history, code changes, experiments and how the pipeline works

Written 2026-12-03. Covers all of our work on `C:\workspace\phase-1\registerrag_clean`, from the first
30-question MuSiQue run to the candidate-pool experiment.

Paths are relative to `C:\workspace\phase-1\registerrag_clean\` unless they start with `..\` (= `C:\workspace\phase-1\`).
Detailed result tables for the later experiments are in `experiments/RESULTS.md`; this file is the overview.

Contents
1. How the pipeline works, step by step (current code)
2. Timeline: what we changed and tested, in order
3. Every code change, by file
4. Configuration: final profile and all switches we added
5. Evaluation tools
6. Data files and scripts
7. What we learned
8. Where everything is

---

## 1. How the pipeline works, step by step (current code)

Entry point: `python -m registerrag.run eval ... --stage 2 --profile <json>` → `registerrag/run.py` →
`Stage2Pipeline.run_question()` in `registerrag/pipeline/stage2.py`.

### 1.0 Offline: building the corpus and index (`run.py build`)

| step | what happens | code |
|---|---|---|
| a. Sentence split | Each MuSiQue paragraph is split into sentences by qwen2.5:7b (our prompt), or by a regex splitter. IDs keep the hierarchy `question_id` → `{qid}__p{idx}` → `{qid}__p{idx}__s{n}`. | `..\split_sentences.py`, checked by `..\verify_sentence_ids.py` |
| b. Load | `load_musique(..., sentences_file=...)` attaches the pre-split sentences to each paragraph. | `registerrag/data_loaders.py` |
| c. Units | One `EvidenceUnit` per sentence: id, text, document title, sentence index, and spaCy (`en_core_web_sm`) named entities (`entity_mentions`). | `registerrag/corpus/processor.py` |
| d. Index | BM25 index + dense index (FAISS) with the embedding model (final: `BAAI/bge-small-en-v1.5`). | `registerrag/corpus/indexer.py` |
| e. Graph | Evidence graph with edges between adjacent sentences, sentences sharing an entity, and semantically similar sentences. | `registerrag/corpus/graph.py` |

Index of the final run: `runs/musique100_balanced/bge_v4_replan/index/` (7,815 sentences).

### 1.1 Per question

```
question
  │
  ├─ [hop count: optional, off]            compiler.predict_hops
  ├─ 1. Planner → requirements R1..Rn       compiler.compile_requirements
  ├─ 2. Order by dependencies               compiler.topological_order
  │
  ├─ 3. For each step, dependencies first:
  │     a. Retrieve candidates              retriever._retrieve_multi      (pool 30; 50 in experiment 6)
  │     b. Rerank with cross-encoder        verifier.rerank                (top 10 → SUPPORT)
  │     c. Extract the step's answer        register.add                   (binding)
  │     d. [neighbour fallback, optional]   stage2._add / _widen
  │
  ├─ 4. Backtracking for failed steps       stage2._backtrack
  ├─ 5. Proof certificate                   proof.build_proof_certificate
  ├─ 6. Final answer                        generator.generate_answer_stage2
  │
  └─ 7. Replan on failure (once)            stage2.run_question  (second attempt kept only if complete)
```

**1. Planner** (`pipeline/compiler.py`, `compile_requirements`). One qwen2.5:7b call splits the question into
2–6 requirements. Each has an `information_need` (used as its search query), `depends_on` (earlier steps
whose answers it needs, written as `[R1]`), and an `expected_answer_type`. Optional:
- nested rules (inside-out unfolding, one relation per step): `planner_nested_rules_enabled`;
- identity collapse (drop "Who is <Name>?" steps): `planner_identity_collapse_enabled`;
- a hop target (experiment 5): "this question needs exactly N hops", with one retry on a count mismatch.

**2. Ordering** (`topological_order`, then the scheduler in `_run_once`). Steps whose dependencies are
solved run first; among those, the step that most later steps wait on goes first.

**3a. Retrieval** (`pipeline/retriever.py`, `_retrieve_multi`).
- Earlier answers are put into the step text (`[R1]` → "Czechoslovakia").
- Up to 3 query variants: the filled-in step, earlier answers + step, and the earlier answer alone.
- Each variant runs a hybrid search (BM25 + dense, `hybrid_lambda` 0.5) for the top `top_k_multi_query`
  (30) sentences. The lists are merged with reciprocal-rank fusion (RRF).
- Graph expansion adds neighbours of the top 5 hits. A title boost lifts sentences from an article whose
  title matches an earlier answer. The entity anchor injects sentences from that article.
- The fused list is cut to the pool size (30) → candidate pool.

**3b. Reranking** (`pipeline/verifier.py`, `rerank`). The cross-encoder `ms-marco-MiniLM-L-6-v2` scores each
(query, "Title: sentence") pair. The top `top_k_final` = 10 are labelled SUPPORT.
- The query is the plain step (`rerank_query_mode = step`). Other modes from experiment 2 exist but are off.
- Scores are raw logits; for BAAI rerankers the sigmoid is switched off so the thresholds stay valid.

**3c. Answer extraction ("binding")** (`pipeline/register.py`, `RegisterManager.add`).
- For dependent steps, sentences from the earlier answer's own article are tried first.
- **Joint call first:** one LLM call reads the top 5 SUPPORT sentences together (`joint_binding_first`).
- If that gives no valid answer: one call per sentence over the top 2 (`binding_max_candidates` = 2).
- If still nothing and the step depends on an earlier one: a plain-prompt retry over the earlier entity's
  own article (anchor fallback).
- Every answer is checked (`is_valid_binding`): no pronouns or stubs, the right type, not the same as
  the entity the step builds on, at most 12 words.
- The result goes into the **register**: binding, status (supported / missing), confidence from the
  rerank score, and the top 3 SUPPORT sentence ids as evidence.

**3d. Neighbour fallback** (`stage2._add`, experiment 4, off in the final profile). If the step found no
answer, extraction runs once more with each SUPPORT sentence shown inside its ±1 / ±2 / whole-paragraph
window. The retry is kept only if it finds an answer; otherwise the register is restored.

**4. Backtracking** (`stage2._backtrack`). A dependent step that is still missing is re-run once for each of
up to 3 other values of the step it depends on (e.g. other names from that step's sentences). The first
value under which it finds an answer is kept; otherwise everything is restored.
(Gap fill, an older re-query loop, exists but is off: it cost many calls for no gain.)

**5. Proof certificate** (`pipeline/proof.py`). From the supported steps only: a greedy set cover picks the
fewest sentences covering every supported step, then removes redundant ones, then makes sure each
step's sentence actually contains its answer. Missing steps contribute nothing to the certificate.

**6. Final answer** (`pipeline/generator.py`, `generate_answer_stage2`). One qwen2.5:7b call sees:
- the chain of step answers (R1 → binding, R2 → binding, …),
- the proof-certificate sentences,
- **for each missing step, its top 3 SUPPORT sentences** (`missing_step_evidence_enabled`), and
- in the replan attempt, each step's top-1 reranked sentence (`answer_context_per_step` = 1).

After that come self-consistency voting, answer checks (type check, comparison / choice handling),
and an answer-verify retry when the cross-encoder scores the answer very low.
`answer_unit_ids` in `results.jsonl` records exactly what the answer call saw.

**7. Replan on failure** (`stage2.run_question`). If any step is missing or the answer is a refusal, the
whole question is run once more with the nested planner, identity collapse and top-1 context per step.
The second answer is used only if every one of its steps is supported; otherwise the first answer stands.
Both attempts are written as traces (`<qid>.md` and `<qid>__replan.md`).

**Outputs per run** (`<run>/eval/`): `results.jsonl` (one row per question), `score.json` (alias-aware
EM/F1), `summary.json`, `config.json`, and `traces/<qid>.md` (plan, candidates, rerank scores, bindings,
register, proof certificate, answer).

---

## 2. Timeline: what we changed and tested, in order

All runs use qwen2.5:7b via Ollama (temperature 0) and an SQLite LLM cache per run.

### Phase A: sentences as retrieval units, 30 questions (`..\musique_30_sample.json`)
- **Built:** the LLM sentence splitter and its ID check (`..\split_sentences.py`, `..\verify_sentence_ids.py`),
  and support for pre-split sentence files in the loader (`--sentences-file`).
- **Tested:** LLM split vs regex split; RegisterRAG vs ChunkRAG and LiveLedger.

| system (30 q) | EM | F1 | tokens / q | LLM calls / q |
|---|---|---|---|---|
| ChunkRAG | 0.133 | 0.173 | 8,455 | 1 |
| LiveLedger | 0.300 | 0.393 | 20,129 | 6.5 |
| RegisterRAG, regex split | 0.367 | 0.397 | 11,892 | 41.9 |
| RegisterRAG, LLM split | 0.367 | 0.383 | 9,806 | 34.5 |

### Phase B: cutting LLM calls without losing EM/F1 (30 q, `runs/musique30/call_reduction/`)
- **Added:** `binding_max_candidates` (cap on one-at-a-time extraction calls per step).
- **Found:** joint-first extraction alone increased calls; the cost came from gap fill and the fallbacks.
- **Result:** profile `registerrag_v2_jointfirst_cap2_nogap` (joint call first, at most 2 single-sentence
  calls, gap fill off): **EM 0.367 / F1 0.397 at 11.1 calls and 3,929 tokens per question**
  (from 34.5 calls). This became the base config.

### Phase C: 100 questions, embeddings (`runs/musique100/`, `..\musique_100_sample.json`)

| run | EM | F1 |
|---|---|---|
| all-MiniLM-L6-v2 (`jointfirst_cap2_nogap`) | 0.35 | 0.453 |
| bge-small-en-v1.5 | 0.34 | 0.438 |
| bge-small + query prefix + graph threshold 0.81 | 0.32 | 0.431 |
| regex split | 0.32 | 0.418 |

- **Added:** `embedding_query_prefix` (bge's query instruction), `-RegexSplit` in the run script.
- Also: alias-aware counting of correct answers, a gemma3:27b judge (0–10, correct > 7), and the 4-system
  comparison CSVs. On the judge, RegisterRAG had the most correct answers (49 vs LiveLedger 44, ChunkRAG 26).

### Phase D: a clean, balanced test set and strict failure analysis
- **Built:** `..\musique_100_balanced.json` (34 / 33 / 33 of 2/3/4-hop from MuSiQue dev; no two questions
  share a supporting paragraph, sub-question or answer; chosen with an integer program).
- **Added:** `tools/cascade_eval.py` (strict cascade: retrieval → reranking → selection → generation,
  each conditioned on the stage before; precision, recall, F1).
- **Baseline (MiniLM, cap2_nogap): EM 0.300 / F1 0.399**; 2/3/4-hop EM 0.588 / 0.151 / 0.151.

### Phase E: answer-stage fixes, chosen on separate dev sets
- **Built:** dev sets disjoint from the test set: `..\musique_100_devtune.json` and `..\hotpot_100_devtune.json`.
  Rule: keep a fix only if it doesn't lower EM/F1 on either dev set.
- **Added (all off by default):**
  - `answer_minimal_span_enabled` (shortest answer copied from the text),
  - `answer_repair_enabled` (re-answer once on a refusal / wrong type),
  - `answer_context_per_step` (show each step's top-n sentences to the answer call).
- **Result:** every fix helped HotpotQA and hurt MuSiQue dev, so none was kept.

| variant | MuSiQue dev | HotpotQA dev | balanced test |
|---|---|---|---|
| base | 0.40 / 0.493 | 0.45 / 0.583 | 0.300 / 0.399 |
| span | 0.39 / 0.483 | 0.48 / 0.597 | 0.310 / 0.402 |
| repair | 0.40 / 0.493 | 0.45 / 0.583 | 0.300 / 0.399 |
| ctx2 | 0.39 / 0.482 | 0.47 / 0.603 | 0.300 / 0.412 |
| all three | 0.37 / 0.466 | 0.48 / 0.613 | 0.310 / 0.420 |

### Phase F: planning fixes and the final config
- **Added:** nested (inside-out) planner rules, identity collapse, and **replan on failure**.
- Dev results (EM / F1): nested planner everywhere: MuSiQue 0.37, HotpotQA 0.49 (hurts MuSiQue);
  replan on failure only: **MuSiQue 0.41 / 0.519, HotpotQA 0.46 / 0.597** (no loss on either). Kept.
- Then bge-small with replan:

| test set (balanced) | EM | F1 | 2 / 3 / 4-hop EM | calls / q | tokens / q |
|---|---|---|---|---|---|
| MiniLM baseline | 0.300 | 0.399 | 0.588 / 0.151 / 0.151 | 11.1 | 3,959 |
| MiniLM + replan | 0.320 | 0.414 | 0.559 / 0.151 / 0.242 | 18.3 | 6,709 |
| **bge-small + replan (final run)** | **0.360** | **0.456** | 0.559 / 0.242 / 0.273 | 18.0 | 6,678 |

Final run: `runs/musique100_balanced/bge_v4_replan/`, profile `profiles/registerrag_v4_replan.json`.
Zip: `..\final_run_bge_v4_replan.zip`.

### Phase G: experiments on the final config (all in `experiments/`)

| # | experiment | what changed | best EM (base 0.36) | verdict |
|---|---|---|---|---|
| 0 | abstention | abstain if any step is missing | 41 abstained, 30/59 correct (0.508) | measure, no code path change |
| 1 | `topk_reranker` | rerank top 20; BAAI reranker; extraction reads 10/4 | 0.38 (extraction 10/4) | reranker not the bottleneck |
| 2 | `rerank_query` | context in the cross-encoder query (5 modes) | 0.34 | hurts (earlier-hop leak) |
| 3 | `neighbour_window` | neighbouring sentences always shown | 0.33 | hurts (rival values) |
| 4 | `neighbour_fallback` | neighbours only for failed steps | **0.41** (paragraph) | best result |
| 5 | `hop_count` | predict hop count, plan exactly N steps | 0.30 (gold count 0.35) | doesn't help |
| 6 | `candidate_pool` | candidate pool 30 → 50 | 0.38, +2 / −0 questions | helps, accuracy up |

Diagnostics run alongside (no code change): strict recall of the answer sentence, earlier-hop leak,
why answer sentences are never retrieved (mostly later hops; sentences without their article title), and the
"answer from a missing step" shortcut (2 correct answers per run come only from missing-step sentences).

---

## 3. Every code change, by file

All new behaviour sits behind config switches whose defaults reproduce the earlier behaviour.

### Outside the package (`C:\workspace\phase-1\`)
| file | change |
|---|---|
| `split_sentences.py` | New. LLM sentence splitter (qwen2.5:7b, `NUM_CTX` 8192), resumable cache per paragraph, windowing for long paragraphs, regex fallback after 3 failed JSON parses. Writes nested JSON + `_flat.jsonl`. |
| `verify_sentence_ids.py` | New. Checks question/paragraph/sentence IDs, contiguous indexes, unchanged text; exits 1 on error. |
| `build_musique100_balanced.py` | New. Builds the balanced test set with an integer program (scipy milp). |
| `build_dev_sets.py` | New. Builds the MuSiQue and HotpotQA dev sets, disjoint from the test set. |
| `compare_musique30.py`, `compare_musique100.py`, `judge_0to10.py` | New. System comparison CSVs and the gemma3:27b judge (they still point at files later moved to `experiments-old`). |

### `registerrag/data_loaders.py`
- `_load_sentence_file(path)` and `load_musique(..., sentences_file=...)`: use pre-split sentences, keyed
  `{qid}__p{idx}`; a missing paragraph raises an error.

### `registerrag/corpus/processor.py`
- Units take their IDs from the sentence file (`sentence_ids`), so trace IDs match the split files.

### `registerrag/run.py`
- `build --sentences-file`. Profiles are applied as JSON config overrides (`--profile`; unknown keys are errors).

### `registerrag/config.py` (switches added)
See section 4 for the full list.

### `registerrag/pipeline/retriever.py`
- `embedding_query_prefix`: the prefix is added to every query before encoding (for bge).
- Uses `top_k_multi_query` as both the per-variant depth and the fused pool size (experiment 6 raised it).

### `registerrag/pipeline/register.py`
- `binding_max_candidates`: caps the one-sentence-at-a-time extraction calls (and the anchor fallback loop).
- `_clip(text, n)`: in the extraction prompts the sentence-length cut-offs (900 / 700 / 600 characters)
  become `support_window_max_chars` when neighbour windows are on.

### `registerrag/pipeline/compiler.py`
- Nested planner rules and examples (`NESTED_RULES`, `NESTED_EXAMPLES`), identity collapse.
- `HOP_PROMPT`, `predict_hops()`, `_hop_instruction()`, and `compile_requirements(..., n_hops)` with one
  retry on a count mismatch (experiment 5).

### `registerrag/pipeline/verifier.py`
- Forces raw-logit output for rerankers that default to a sigmoid (BAAI), so score thresholds stay valid.
- `rerank_query_mode` modes (step, combined, chain, parent_step, full, triple), `set_context()`,
  `_ancestors()`, `_mode_query()`, and `last_queries` for the trace (experiment 2).

### `registerrag/pipeline/stage2.py`
- `run_question`: **replan on failure** (`_REPLAN_OVERRIDES`, `_complete`).
- Context per step and the "shown" units passed to the generator; `answer_unit_ids` = what the answer call saw.
- `_rerank()`: every rerank goes through it; it adds neighbour windows when `support_window` is set.
- `_add()`: the **neighbour fallback** with snapshot / restore.
- `_par_key()`, `_paragraph()`, `_window()`, `_widen()`: neighbour windows (copies units, keeps ranks).
- `_hop_target()`: predicted or gold hop count.
- Trace gets rerank queries, windows and fallback results; `QuestionResult.hop_target` is recorded.

### `registerrag/pipeline/generator.py`
- `generate_answer_stage2(..., context_units, shown_out)`: extra context and a record of what was shown.
- `_answer_problem()`, `_repair_answer()`, `_REPAIR_SYSTEM` (answer repair, off).
- Minimal-span rule (off).

### `registerrag/tracing/trace.py`
- Shows all SUPPORT rows (not a fixed 10) and the "Pool beyond top-N" line.
- New lines: `**Rerank query:**`, `**Neighbour fallback:**`, `**Shown with neighbours:**`.

### `registerrag/models.py`
- `QuestionResult.hop_target`.

---

## 4. Configuration

### Final profile `profiles/registerrag_v4_replan.json` (key settings)

| setting | value | meaning |
|---|---|---|
| embedding | BAAI/bge-small-en-v1.5 | dense retrieval |
| `top_k_multi_query` | 30 | candidate pool per step (50 recommended after experiment 6) |
| cross-encoder | ms-marco-MiniLM-L-6-v2 | reranker |
| `top_k_final` | 10 | SUPPORT sentences per step |
| `joint_binding_first` | true | one joint extraction call over the top 5 first |
| `binding_max_candidates` | 2 | then at most 2 single-sentence calls |
| `gap_fill_enabled` | false | old re-query loop off (cost) |
| `backtrack_enabled` | true | retry dependent steps with other earlier values |
| `missing_step_evidence_enabled` | true | missing steps' top 3 sentences go to the answer call |
| `self_consistency_enabled` | true | answer voting |
| `replan_on_failure_enabled` | true | second attempt with the nested planner if any step is missing |

### Switches we added (all default to the old behaviour)

| switch | default | added in | effect |
|---|---|---|---|
| `binding_max_candidates` | 0 (no cap) | B | cap single-sentence extraction calls |
| `embedding_query_prefix` | "" | C | query instruction for bge |
| `answer_minimal_span_enabled` | false | E | shortest-span answer rule |
| `answer_repair_enabled` | false | E | re-answer once on a refusal / wrong type |
| `answer_context_per_step` | 0 | E | each step's top-n sentences in the answer call |
| `planner_nested_rules_enabled` | false | F | inside-out planner |
| `planner_identity_collapse_enabled` | false | F | drop "Who is <Name>?" steps |
| `replan_on_failure_enabled` | false | F | whole-question second attempt |
| `rerank_query_mode`, `rerank_parent_weight` | "step", 0.5 | G2 | query side of the cross-encoder |
| `support_window`, `support_window_max_chars` | 0, 1500 | G3 | neighbours always shown |
| `support_window_fallback` | 0 | G4 | neighbours only for failed steps |
| `hop_count_mode`, `hop_oracle_path` | "off", "" | G5 | hop prediction / gold count |

Recommended next config (from the experiments): final profile + `support_window_fallback = -1` (or 1 for
precision) + `top_k_multi_query = 50`. The combination has not been run yet.

---

## 5. Evaluation tools (`tools/`)

| tool | added | what it measures |
|---|---|---|
| `hop_binding_analysis.py` | B | per-hop binding vs the gold decomposition |
| `call_breakdown.py` | B | replays a run from its cache and attributes each LLM call to a function |
| `recheck_recall.py` | B | pool vs context recall, unified failure classes |
| `cascade_eval.py` | D | strict failure cascade (retrieval → reranking → selection → generation), P / R / F1 |
| `abstain_eval.py` | G0 | abstain if a step is missing / refusal / no evidence; coverage and accuracy of answers given |
| `strict_recall.py` | G1 | per hop: is the sentence holding the answer retrieved / top 10 / read by extraction / in the answer call; earlier-hop leak; window what-ifs |
| `compare_runs.py` | G1 | side-by-side comparison of runs + per-question changes (`results/comparison.md`) |
| `experiments/hop_count/hop_eval.py` | G5 | planner and predicted hop count vs gold |
| `experiments/neighbour_fallback/fallback_tally.py` | G4 | fallback retries and recoveries |

Pre-existing tools we used: `judge.py`, `report.py`, `failure_analysis.py`.

Metric notes:
- **EM / F1** are alias-aware (`score.json`). F1 is SQuAD token F1 (harmonic mean of token precision and
  recall), best over the gold answer and its aliases, averaged over questions. `summary.json` EM is not
  alias-aware (final run: 0.32 vs 0.36).
- **Run-to-run noise** with a fresh cache is about ±2 EM; runs that reuse a cache replay exactly.

---

## 6. Data files and scripts

| file | what |
|---|---|
| `..\musique_100_balanced.json` | **test set**, 100 questions, 34 / 33 / 33 |
| `..\musique_100_balanced_sentences*.json(l)` | its LLM sentence split (7,815 sentences) |
| `..\musique_100_devtune.json`, `..\hotpot_100_devtune.json` | dev sets used to choose fixes |
| `..\musique_dev.json` | MuSiQue dev (answerable), source of the sets |
| `..\musique_30_sample.json`, `..\musique_100_sample.json` | earlier sets (phases A–C) |
| `run_musique30.ps1`, `run_call_reduction.ps1`, `run_musique100.ps1` | phases A–C |
| `run_musique100_balanced.ps1`, `run_devtune.ps1`, `run_balanced_variants.ps1` | phases D–F |
| `experiments/<name>/run_all.ps1` | each experiment in phase G |

Python used for all runs: `C:\workspace\registerrag-1\.venv\Scripts\python.exe`.

---

## 7. What we learned

1. **Sentences work as retrieval units.** With the LLM split, RegisterRAG beat chunk-based systems, and
   most LLM calls could be cut (34.5 → 11 per question) without losing EM.
2. **Answer-stage tweaks don't transfer.** Span, repair and wider context helped HotpotQA but hurt MuSiQue.
3. **Planning matters, but the count doesn't.** Replanning on failure helped (especially 4-hop); forcing a
   hop count did not, even the gold count. What matters is that each step names a concrete entity and is
   searchable.
4. **The weak point is each step finding its own answer.** Better rerankers, context in the query and the
   right hop count left EM flat or lower.
5. **Extra text helps only where a step already failed.** Always-on neighbours hurt; neighbours as a fallback
   gave the best result (EM 0.41).
6. **A larger candidate pool is a free gain** (EM 0.38, no losses), because the LLM still reads only 5 sentences.
7. **Errors compound over hops**, so 4-hop moves most in every experiment; and answering more questions
   usually also means more wrong answers, so EM is reported with abstained / answered / correct.
8. **Remaining losses:** answer sentences never retrieved (mostly later hops, sentences that don't name their
   article), plans with placeholders like "Country B", and a few answers taken from missing steps.

Proposed next steps (not yet run): fallback + pool 50 together; title-prefixed sentence index; entity-based
candidates for dependent steps; planner checks for placeholders / unused steps; MuSiQue-train examples for
the planner.

---

## 8. Where everything is

| what | path |
|---|---|
| This file | `PROJECT_HISTORY.md` |
| All experiment results and analysis | `experiments/RESULTS.md` |
| Final run | `runs/musique100_balanced/bge_v4_replan/` |
| Final run zip | `..\final_run_bge_v4_replan.zip` |
| Experiments | `experiments/{topk_reranker, rerank_query, neighbour_window, neighbour_fallback, hop_count, candidate_pool}/` (each with `README.md` and `results/comparison.md`) |
| Phase A–B runs | `runs/musique30/` |
| Phase C runs | `runs/musique100/` |
| Phase D–F runs | `runs/musique100_balanced/` (`minilm_*`, `v3_*`, `bge_v4_replan`) and `runs/devtune/{musique,hotpot}/` |
| Profiles | `profiles/` |
| Older outputs moved by you | `..\experiments-old\` |
