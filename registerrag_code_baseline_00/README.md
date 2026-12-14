# Final run: RegisterRAG v4_replan + BAAI/bge-small-en-v1.5 on MuSiQue-100 (balanced)

Run date: 2026-11-30 (finished 23:40). LLM: qwen2.5:7b (Ollama, temperature 0). Profile: profiles/registerrag_v4_replan.json
Dataset: musique_100_balanced.json, 100 chain-disjoint questions (2/3/4-hop = 34/33/33), selected from musique_dev.json

Results (run/bge_v4_replan/eval/summary.json): EM 0.32, F1 0.427, doc recall 0.922, mean LLM calls 3.4, mean latency 13.7 s
Score table (run/bge_v4_replan/eval.log): EM 0.36, F1 0.456 (2-hop 0.559 EM, 3-hop 0.242 EM, 4-hop 0.273 EM)

Layout
  codebase/                    phase-1 top-level scripts (sentence split, id check, set builders, judge, comparisons)
  codebase/registerrag_clean/  the registerrag package, tools/, profiles/, run scripts (*.ps1)
                               registerrag/data/ (3 GB raw HotpotQA/2Wiki/MuSiQue dumps) is left out: this run does not read it
  run/bge_v4_replan/           index/, eval/ (config, results, scores, per-question traces), cascade/, build/eval/cascade logs
  logs/                        top-level driver log and sentence-split log
  dataset/                     final 100-question set, LLM sentence split (+cache), source dev set and earlier samples
  artifacts/llm_cache/         SQLite LLM response cache, so the eval can be replayed exactly without Ollama
  MANIFEST.sha256              SHA-256 for every file

Reproduce (from codebase/registerrag_clean, with the dataset files placed one directory up, as in the original workspace):
  .\run_musique100_balanced.ps1 -Profile profiles\registerrag_v4_replan.json -Embedding BAAI/bge-small-en-v1.5 -Name bge_v4_replan -SkipSplit
  (copy artifacts/llm_cache/*.sqlite to codebase/registerrag_clean/cache/ to replay cached LLM calls; edit $Py to your python)
