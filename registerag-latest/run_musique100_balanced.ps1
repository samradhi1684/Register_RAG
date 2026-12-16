# RegisterRAG best config (joint binding first + cap 2 + gap fill off), all-MiniLM-L6-v2,
# on the balanced, chain-disjoint 100-question set (musique_100_balanced.json: 2/3/4-hop = 34/33/33).
# 1) LLM sentence split (qwen2.5:7b; cache seeded from the previous 100-set for the 67 shared questions)
# 2) verify sentence ids  3) build index  4) eval  5) cascade evaluation (tools\cascade_eval.py)
# Output: runs\musique100_balanced\<Name>\{index, eval\, build.log, eval.log, cascade\}
param(
    [string] $Model = "qwen2.5:7b",
    [string] $Profile = "profiles\registerrag_v2_jointfirst_cap2_nogap.json",
    [string] $Py = "C:\workspace\registerrag-1\.venv\Scripts\python.exe",
    [string] $Embedding = "all-MiniLM-L6-v2",
    [string] $Name = "minilm_jointfirst_cap2_nogap",
    [switch] $SkipSplit
)
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONHASHSEED = "0"
Set-Location $PSScriptRoot
$data = "..\musique_100_balanced.json"
$sentFlat = "..\musique_100_balanced_sentences_flat.jsonl"
$base = "runs\musique100_balanced\$Name"
$idx = "$base\index"
$m = $Model -replace "[:/]", "-"
New-Item -ItemType Directory -Force $base | Out-Null

if (-not $SkipSplit) {
    Write-Host "=== 1. sentence splitting"
    Push-Location ..
    & $Py -u split_sentences.py musique_100_balanced.json musique_100_balanced_sentences.json *> split_log_100_balanced.txt
    Write-Host "=== 2. verify sentence ids"
    & $Py verify_sentence_ids.py musique_100_balanced_sentences.json musique_100_balanced.json *>> split_log_100_balanced.txt
    if ($LASTEXITCODE -ne 0) { Pop-Location; Write-Host "sentence id check FAILED"; exit 1 }
    Pop-Location
}

Write-Host "=== 3. build index ($Embedding)"
& $Py -m registerrag.run build --data $data --format musique --index-dir $idx --profile $Profile --sentences-file $sentFlat `
    --embedding-model $Embedding *> "$base\build.log"
Write-Host "=== 4. eval ($Model, $Profile, $Embedding)"
& $Py -m registerrag.run eval --data $data --format musique --provider ollama --model $Model --stage 2 `
    --index-dir $idx --runs-dir $base --profile $Profile --embedding-model $Embedding `
    --llm-cache "cache\musique100-balanced-$Name-$m.sqlite" --run-name eval *> "$base\eval.log"
& $Py -m registerrag.run score --data $data --format musique --index-dir $idx --runs-dir $base --run-name eval *>> "$base\eval.log"
Write-Host "=== 5. cascade evaluation"
& $Py tools\cascade_eval.py "$base\eval" $data $sentFlat "$base\cascade" *> "$base\cascade.log"
Write-Host "=== done"
