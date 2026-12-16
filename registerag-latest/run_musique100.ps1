# RegisterRAG best config (joint binding first + cap 2 + gap fill off) on the 100-question MuSiQue set.
# Corpus = the 100 questions' 2000 paragraphs; retrieval units = qwen2.5:7b v3 LLM-split sentences.
# 1) split sentences (reuses the 30-question v3 cache), 2) verify ids, 3) build index, 4) eval/score/judge/report
# Output: runs\musique100\jointfirst_cap2_nogap\{index, eval\, build.log, eval.log}
param(
    [string] $Model = "qwen2.5:7b",
    [string] $Profile = "profiles\registerrag_v2_jointfirst_cap2_nogap.json",
    [string] $Py = "C:\workspace\registerrag-1\.venv\Scripts\python.exe",
    [string] $Embedding = "all-MiniLM-L6-v2",      # e.g. BAAI/bge-small-en-v1.5 (used at build AND eval)
    [string] $Name = "jointfirst_cap2_nogap",      # output folder under runs\musique100\
    [switch] $SkipSplit,                           # sentences already split + verified
    [switch] $RegexSplit                           # use RegisterRAG's built-in regex sentence split (no LLM split file)
)
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONHASHSEED = "0"
Set-Location $PSScriptRoot
$data = "..\musique_100_sample.json"
$sentJson = "..\musique_100_sentences_v3.json"
$sentFlat = "..\musique_100_sentences_v3_flat.jsonl"
$base = "runs\musique100\$Name"
$idx = "$base\index"
$m = $Model -replace "[:/]", "-"
New-Item -ItemType Directory -Force $base | Out-Null

if (-not $SkipSplit) {
    Write-Host "=== 1. sentence splitting"
    Push-Location ..
    & $Py -u split_sentences.py musique_100_sample.json musique_100_sentences_v3.json *> split_log_100_v3.txt
    Write-Host "=== 2. verify sentence ids"
    & $Py verify_sentence_ids.py musique_100_sentences_v3.json musique_100_sample.json *>> split_log_100_v3.txt
    if ($LASTEXITCODE -ne 0) { Pop-Location; Write-Host "sentence id check FAILED"; exit 1 }
    Pop-Location
}

Write-Host "=== 3. build index ($Embedding)"
$sentArgs = if ($RegexSplit) { @() } else { @("--sentences-file", $sentFlat) }
& $Py -m registerrag.run build --data $data --format musique --index-dir $idx --profile $Profile @sentArgs `
    --embedding-model $Embedding *> "$base\build.log"
Write-Host "=== 4. eval ($Model, $Profile, $Embedding)"
& $Py -m registerrag.run eval --data $data --format musique --provider ollama --model $Model --stage 2 `
    --index-dir $idx --runs-dir $base --profile $Profile --embedding-model $Embedding `
    --llm-cache "cache\musique100-$Name-$m.sqlite" --run-name eval *> "$base\eval.log"
& $Py -m registerrag.run score --data $data --format musique --index-dir $idx --runs-dir $base --run-name eval *>> "$base\eval.log"
& $Py tools\judge.py "$base\eval" *>> "$base\eval.log"
& $Py tools\report.py "$base\eval" musique $data $idx ""
Write-Host "=== done"
