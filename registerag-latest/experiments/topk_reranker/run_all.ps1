# Top-k / reranker experiment on the final setup (registerrag_v4_replan, bge-small-en-v1.5,
# qwen2.5:7b, musique_100_balanced). Only the cross-encoder stage changes:
#   01_k20_msmarco : top_k_final 20, cross-encoder/ms-marco-MiniLM-L-6-v2
#   02_k10_bge     : top_k_final 10, BAAI/bge-reranker-v2-m3
#   03_k20_bge     : top_k_final 20, BAAI/bge-reranker-v2-m3
# All runs reuse the final run's index (identical retrieval) and start from a copy of its LLM
# cache (identical prompts get identical answers). Per run: eval -> score -> cascade -> abstain.
# Output: experiments\topk_reranker\runs\<name>\{eval\, cascade\, abstain\, eval.log, cascade.log}
param(
    [string[]] $Names = @("01_k20_msmarco", "02_k10_bge", "03_k20_bge"),
    [string] $Model = "qwen2.5:7b",
    [string] $Py = "C:\workspace\registerrag-1\.venv\Scripts\python.exe"
)
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONHASHSEED = "0"
Set-Location (Resolve-Path "$PSScriptRoot\..\..")          # registerrag_clean
$exp = "experiments\topk_reranker"
$data = "..\musique_100_balanced.json"
$sentFlat = "..\musique_100_balanced_sentences_flat.jsonl"
$idx = "runs\musique100_balanced\bge_v4_replan\index"
$emb = "BAAI/bge-small-en-v1.5"
$m = $Model -replace "[:/]", "-"
$status = "$exp\run_all.log"

foreach ($n in $Names) {
    $base = "$exp\runs\$n"
    New-Item -ItemType Directory -Force $base | Out-Null
    "$(Get-Date -Format s) START $n" | Add-Content $status
    & $Py -m registerrag.run eval --data $data --format musique --provider ollama --model $Model --stage 2 `
        --index-dir $idx --runs-dir $base --profile "$exp\profiles\$n.json" --embedding-model $emb `
        --llm-cache "$exp\cache\$n-$m.sqlite" --run-name eval *> "$base\eval.log"
    & $Py -m registerrag.run score --data $data --format musique --index-dir $idx --runs-dir $base --run-name eval *>> "$base\eval.log"
    & $Py tools\cascade_eval.py "$base\eval" $data $sentFlat "$base\cascade" *> "$base\cascade.log"
    & $Py tools\abstain_eval.py "$base\eval" "$base\abstain" *> "$base\abstain.log"
    & $Py tools\strict_recall.py "$base\eval" $data $sentFlat "$base\strict" *> "$base\strict.log"
    "$(Get-Date -Format s) DONE $n" | Add-Content $status
}
"$(Get-Date -Format s) ALL DONE" | Add-Content $status
# Note: 01_k20_msmarco was first run before tracing/trace.py printed more than 10 reranked rows
# per step; it is re-run afterwards (all LLM calls cached, so answers are identical) so its
# cascade sees the full top-20.
