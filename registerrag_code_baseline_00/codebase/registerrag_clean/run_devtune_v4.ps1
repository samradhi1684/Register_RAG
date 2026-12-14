# Planner / context variants on the DEV sets (never the test set). Shared LLM cache per dataset.
param(
    [string[]] $Datasets = @("musique", "hotpot"),
    [string[]] $Variants = @("nested", "nested_id", "nested_id_ctx1"),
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
    $cache = "cache\devtune-$ds-$m.sqlite"
    foreach ($v in $Variants) {
        $base = "$root\v4_$v"
        New-Item -ItemType Directory -Force $base | Out-Null
        Write-Host "=== $ds : $v"
        & $Py -m registerrag.run eval --data $data[$ds] --format $fmt[$ds] --provider ollama --model $Model --stage 2 `
            --index-dir $idx --runs-dir $base --profile "profiles\registerrag_v4_$v.json" --llm-cache $cache --run-name eval *> "$base\eval.log"
        & $Py -m registerrag.run score --data $data[$ds] --format $fmt[$ds] --index-dir $idx --runs-dir $base --run-name eval *>> "$base\eval.log"
    }
}
Write-Host "=== done"
