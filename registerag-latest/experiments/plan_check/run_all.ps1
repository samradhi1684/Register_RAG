# Plan-check experiment on the final setup (registerrag_v4_replan, ms-marco-MiniLM-L-6-v2 top 10,
# extraction 5/2, bge-small-en-v1.5, qwen2.5:7b, musique_100_balanced). Only plan_check_enabled changes
# (+ plan_check_min_steps 2, one correction round): see registerrag/pipeline/plan_check.py.
# Same index as the final run; LLM cache seeded from the final run's cache, so questions whose plan
# passes the check replay exactly. Per run: eval -> score -> cascade -> abstain -> strict.
# Output: experiments\plan_check\runs\<name>\{eval\, cascade\, abstain\, strict\, *.log}
param(
    [string[]] $Names = @("01_plan_check"),
    [string] $Model = "qwen2.5:7b",
    [string] $Py = "C:\workspace\registerrag-1\.venv\Scripts\python.exe"
)
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONHASHSEED = "0"
Set-Location (Resolve-Path "$PSScriptRoot\..\..")          # registerrag_clean
$exp = "experiments\plan_check"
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
