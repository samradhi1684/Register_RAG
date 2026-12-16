# Fix development on held-out DEV sets (never the test set musique_100_balanced.json).
#   musique : ..\musique_100_devtune.json (chain-disjoint from the test set), regex sentence split
#   hotpot  : ..\hotpot_100_devtune.json  (second dataset: fixes must not be MuSiQue-specific)
# Variants share one LLM cache per dataset, so binding calls are reused and only the
# answer step differs (fast; latency numbers of the variant runs are therefore not real).
# Output: runs\devtune\<dataset>\<variant>\eval\
param(
    [string[]] $Datasets = @("musique", "hotpot"),
    [string[]] $Variants = @("base", "span", "repair", "ctx2", "span_repair", "all"),
    [string] $Py = "C:\workspace\registerrag-1\.venv\Scripts\python.exe",
    [string] $Model = "qwen2.5:7b"
)
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONHASHSEED = "0"
Set-Location $PSScriptRoot
[Environment]::CurrentDirectory = (Get-Location).Path
$m = $Model -replace "[:/]", "-"
$data = @{ musique = "..\musique_100_devtune.json"; hotpot = "..\hotpot_100_devtune.json" }
$fmt = @{ musique = "musique"; hotpot = "hotpotqa" }
foreach ($ds in $Datasets) {
    $root = "runs\devtune\$ds"
    $idx = "$root\index"
    New-Item -ItemType Directory -Force $root | Out-Null
    if (-not (Test-Path "$idx\units.pkl")) {
        Write-Host "=== $ds : build index (regex split, all-MiniLM-L6-v2)"
        & $Py -m registerrag.run build --data $data[$ds] --format $fmt[$ds] --index-dir $idx `
            --profile profiles\registerrag_v2_jointfirst_cap2_nogap.json *> "$root\build.log"
    }
    foreach ($v in $Variants) {
        $prof = if ($v -eq "base") { "profiles\registerrag_v2_jointfirst_cap2_nogap.json" } else { "profiles\registerrag_v3_$v.json" }
        $base = "$root\$v"
        New-Item -ItemType Directory -Force $base | Out-Null
        Write-Host "=== $ds : $v ($prof)"
        & $Py -m registerrag.run eval --data $data[$ds] --format $fmt[$ds] --provider ollama --model $Model --stage 2 `
            --index-dir $idx --runs-dir $base --profile $prof --llm-cache "cache\devtune-$ds-$m.sqlite" --run-name eval *> "$base\eval.log"
        & $Py -m registerrag.run score --data $data[$ds] --format $fmt[$ds] --index-dir $idx --runs-dir $base --run-name eval *>> "$base\eval.log"
    }
}
Write-Host "=== done"
