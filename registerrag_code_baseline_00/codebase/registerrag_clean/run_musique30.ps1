# RegisterRAG on the 30-question MuSiQue sample (corpus = the 30 questions' 600 paragraphs).
#   v3_sentences   : retrieval units = LLM-split, coreference-resolved sentences
#                    (..\musique_30_sentences_v3_flat.jsonl; unit_id = sentence_id)
#   regex_baseline : retrieval units = the built-in regex sentence split (same corpus, for comparison)
# Output: runs\musique30\<variant>\{index, eval\, build.log, eval.log}
param(
    [ValidateSet("v3_sentences", "regex_baseline", "both")] [string] $Variant = "both",
    [string] $Model = "qwen2.5:7b",
    [string] $Profile = "profiles\registerrag_v2.json",
    [string] $Py = "C:\workspace\registerrag-1\.venv\Scripts\python.exe"   # env with spacy/faiss/bm25s/...
)
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONHASHSEED = "0"
Set-Location $PSScriptRoot
$py = $Py
$data = "..\musique_30_sample.json"
$sentences = "..\musique_30_sentences_v3_flat.jsonl"
$m = $Model -replace "[:/]", "-"
$variants = if ($Variant -eq "both") { @("v3_sentences", "regex_baseline") } else { @($Variant) }

foreach ($v in $variants) {
    $base = "runs\musique30\$v"
    $idx = "$base\index"
    New-Item -ItemType Directory -Force $base | Out-Null
    $extra = @(); if ($v -eq "v3_sentences") { $extra = @("--sentences-file", $sentences) }
    Write-Host "=== $v : build"
    & $py -m registerrag.run build --data $data --format musique --index-dir $idx --profile $Profile @extra *> "$base\build.log"
    Write-Host "=== $v : eval ($Model)"
    & $py -m registerrag.run eval --data $data --format musique --provider ollama --model $Model --stage 2 `
        --index-dir $idx --runs-dir $base --profile $Profile --llm-cache "cache\musique30-$v-$m.sqlite" --run-name eval *> "$base\eval.log"
    & $py -m registerrag.run score --data $data --format musique --index-dir $idx --runs-dir $base --run-name eval *>> "$base\eval.log"
    & $py tools\judge.py "$base\eval" *>> "$base\eval.log"
    & $py tools\report.py "$base\eval" musique $data $idx ""
}
