# All fix variants on the TEST set musique_100_balanced.json (LLM-split sentences, all-MiniLM-L6-v2),
# reusing the balanced baseline's index and a COPY of its LLM cache (binding calls are cache hits,
# only the answer step differs -> fast; latency of these runs is not real).
# Each run gets the strict cascade evaluation.  Output: runs\musique100_balanced\v3_<variant>\
param(
    [string[]] $Variants = @("span", "repair", "ctx2", "span_repair", "all"),
    [string] $Py = "C:\workspace\registerrag-1\.venv\Scripts\python.exe",
    [string] $Model = "qwen2.5:7b"
)
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONHASHSEED = "0"
Set-Location $PSScriptRoot
[Environment]::CurrentDirectory = (Get-Location).Path
$m = $Model -replace "[:/]", "-"
$data = "..\musique_100_balanced.json"
$sentFlat = "..\musique_100_balanced_sentences_flat.jsonl"
$idx = "runs\musique100_balanced\minilm_jointfirst_cap2_nogap\index"
$srcCache = "cache\musique100-balanced-minilm_jointfirst_cap2_nogap-$m.sqlite"
$cache = "cache\musique100-balanced-variants-$m.sqlite"
if (-not (Test-Path $cache)) { Copy-Item $srcCache $cache }
foreach ($v in $Variants) {
    $base = "runs\musique100_balanced\v3_$v"
    New-Item -ItemType Directory -Force $base | Out-Null
    Write-Host "=== balanced : $v"
    & $Py -m registerrag.run eval --data $data --format musique --provider ollama --model $Model --stage 2 `
        --index-dir $idx --runs-dir $base --profile "profiles\registerrag_v3_$v.json" `
        --llm-cache $cache --run-name eval *> "$base\eval.log"
    & $Py -m registerrag.run score --data $data --format musique --index-dir $idx --runs-dir $base --run-name eval *>> "$base\eval.log"
    & $Py tools\cascade_eval.py "$base\eval" $data $sentFlat "$base\cascade" *> "$base\cascade.log"
}
Write-Host "=== done"
