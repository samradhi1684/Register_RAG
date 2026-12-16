# Retrieval fusion experiment on the final setup (registerrag_v4_replan). Only the retrieval ranking
# stack changes (retrieval_fusion, see registerrag/pipeline/fusion_retriever.py); planner, extraction
# and answer steps are unchanged.
# Same index as the final run; LLM cache seeded from the final run's cache (the planner calls replay;
# calls that see different evidence are new). Per run: eval -> score -> cascade -> abstain -> strict.
# Output: experiments\fusion\runs\<name>\{eval\, cascade\, abstain\, strict\, *.log}
param(
    [string[]] $Names = @("01_rrf"),
    [string] $Model = "qwen2.5:7b",
    [string] $Py = "C:\workspace\registerrag-1\.venv\Scripts\python.exe"
)
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONHASHSEED = "0"
Set-Location (Resolve-Path "$PSScriptRoot\..\..")          # registerrag_clean
$exp = "experiments\fusion"
$data = "..\musique_100_balanced.json"
$sentFlat = "..\musique_100_balanced_sentences_flat.jsonl"
$idx = "runs\musique100_balanced\bge_v4_replan\index"
$emb = "BAAI/bge-small-en-v1.5"
$m = $Model -replace "[:/]", "-"
$status = "$exp\run_all.log"
$seed = "cache\musique100-balanced-bge_v4_replan-$m.sqlite"

foreach ($n in $Names) {
    $base = "$exp\runs\$n"
    New-Item -ItemType Directory -Force $base | Out-Null
    $cache = "$exp\cache\$n-$m.sqlite"
    if (-not (Test-Path $cache)) { Copy-Item $seed $cache }
    "$(Get-Date -Format s) START $n" | Add-Content $status
    & $Py -m registerrag.run eval --data $data --format musique --provider ollama --model $Model --stage 2 `
        --index-dir $idx --runs-dir $base --profile "$exp\profiles\$n.json" --embedding-model $emb `
        --llm-cache $cache --run-name eval *> "$base\eval.log"
    & $Py -m registerrag.run score --data $data --format musique --index-dir $idx --runs-dir $base --run-name eval *>> "$base\eval.log"
    & $Py tools\cascade_eval.py "$base\eval" $data $sentFlat "$base\cascade" *> "$base\cascade.log"
    & $Py tools\abstain_eval.py "$base\eval" "$base\abstain" *> "$base\abstain.log"
    & $Py tools\strict_recall.py "$base\eval" $data $sentFlat "$base\strict" *> "$base\strict.log"
    "$(Get-Date -Format s) DONE $n" | Add-Content $status
}
"$(Get-Date -Format s) ALL DONE" | Add-Content $status
