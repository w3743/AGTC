param([switch]$Smoke)

$ErrorActionPreference = 'Stop'
$python = 'C:\Users\wangj\AppData\Local\Programs\Python\Python311\python.exe'
$data = 'C:\Users\wangj\agtc_scale16'
Set-Location -LiteralPath $PSScriptRoot
if (-not $env:SCALE16_REFERENCE) {
    $references = @(Get-ChildItem -LiteralPath $data -Directory |
        ForEach-Object { Get-ChildItem -LiteralPath $_.FullName -Directory } |
        Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'runs\neurograph_v8\model.py') })
    if ($references.Count -ne 1) { throw 'Set SCALE16_REFERENCE to the research directory.' }
    $env:SCALE16_REFERENCE = $references[0].FullName
}

$env:CUDA_VISIBLE_DEVICES = '0'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:TRITON_CACHE_DIR = Join-Path $PSScriptRoot 'triton_cache'
$env:TEMP = Join-Path $PSScriptRoot 'temp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Path $env:TEMP -Force | Out-Null

$lock = [IO.File]::Open((Join-Path $PSScriptRoot 'running.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
try {
    if ($Smoke) {
        & $python -X utf8 -u run.py --data $data --output smoke --smoke
    } else {
        & $python -X utf8 -u run.py --data $data --output measurements
    }
    $code = $LASTEXITCODE
} finally {
    $lock.Dispose()
}
exit $code
