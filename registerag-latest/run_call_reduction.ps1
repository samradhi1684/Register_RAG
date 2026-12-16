# Call-reduction experiments on the 30-question MuSiQue sample, v3 LLM-sentence index.
#   jointfirst      : profiles\registerrag_v2_jointfirst.json      (joint binding call first)
#   jointfirst_cap3 : profiles\registerrag_v2_jointfirst_cap3.json (+ max 3 per-sentence calls per step)
# Output: runs\musique30\call_reduction\<name>\{eval\, eval.log}; fresh LLM cache per experiment.
param(
    [string[]] $Variant = @("jointfirst", "jointfirst_cap3"),
    [string] $Model = "qwen2.5:7b",
    [string] $Py = "C:\workspace\registerrag-1\.venv\Scripts\python.exe"
)
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONHASHSEED = "0"
Set-Location $PSScriptRoot
$data = "..\musique_30_sample.json"
$idx = "runs\musique30\v3_sentences\index"
$m = $Model -replace "[:/]", "-"
$variants = $Variant

foreach ($v in $variants) {
    $base = "runs\musique30\call_reduction\$v"
    New-Item -ItemType Directory -Force $base | Out-Null
    $prof = "profiles\registerrag_v2_$v.json"
    Write-Host "=== $v : eval ($Model, $prof)"
    & $Py -m registerrag.run eval --data $data --format musique --provider ollama --model $Model --stage 2 `
        --index-dir $idx --runs-dir $base --profile $prof --llm-cache "cache\musique30-callred-$v-$m.sqlite" --run-name eval *> "$base\eval.log"
    & $Py -m registerrag.run score --data $data --format musique --index-dir $idx --runs-dir $base --run-name eval *>> "$base\eval.log"
    & $Py tools\judge.py "$base\eval" *>> "$base\eval.log"
    & $Py tools\report.py "$base\eval" musique $data $idx ""
}
