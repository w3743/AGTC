param(
    [string[]]$Tasks = @('MQAR-256', 'Patch-CIFAR-10', 'ETTm1-H96'),
    [int[]]$Seeds = @(0),
    [switch]$VerifyOnly
)

$ErrorActionPreference = 'Stop'
$python = 'C:\Users\wangj\AppData\Local\Programs\Python\Python311\python.exe'
$researchRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$runnerRoot = Split-Path -Parent (Split-Path -Parent $researchRoot)
$scale16Data = 'C:\Users\wangj\agtc_scale16'

$cifarDst = Join-Path $runnerRoot '.cache\ortho_bench\cifar-10-python.tar.gz'
$cifarSrc = Join-Path $scale16Data 'cifar-10-python.tar.gz'
if (-not (Test-Path -LiteralPath $cifarDst)) {
    if (-not (Test-Path -LiteralPath $cifarSrc)) {
        throw "缺少 CIFAR-10 数据集: $cifarSrc"
    }
    New-Item -ItemType Directory -Path (Split-Path -Parent $cifarDst) -Force | Out-Null
    Copy-Item -LiteralPath $cifarSrc -Destination $cifarDst -Force
}

$ettDst = Join-Path $runnerRoot '.cache\axiomnet_public_suite_v1\data\ETTm1.csv'
$ettSrc = Join-Path $scale16Data 'ETTm1.csv'
if (-not (Test-Path -LiteralPath $ettDst)) {
    if (-not (Test-Path -LiteralPath $ettSrc)) {
        throw "缺少 ETTm1 数据集: $ettSrc"
    }
    New-Item -ItemType Directory -Path (Split-Path -Parent $ettDst) -Force | Out-Null
    Copy-Item -LiteralPath $ettSrc -Destination $ettDst -Force
}

$env:CUDA_VISIBLE_DEVICES = '0'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONHASHSEED = '0'
$env:NVIDIA_TF32_OVERRIDE = '0'
$env:HF_HUB_OFFLINE = '1'
$env:HF_DATASETS_OFFLINE = '1'
$env:MPLBACKEND = 'Agg'
$env:TRITON_CACHE_DIR = Join-Path $runnerRoot 'triton_cache'
$env:TORCHINDUCTOR_CACHE_DIR = Join-Path $runnerRoot 'inductor_cache'
$env:CUDA_CACHE_PATH = Join-Path $runnerRoot 'cuda_cache'
$env:TEMP = Join-Path $runnerRoot 'temp'
$env:TMP = $env:TEMP
$env:PYTHONPATH = $researchRoot
New-Item -ItemType Directory -Path $env:TRITON_CACHE_DIR, $env:TORCHINDUCTOR_CACHE_DIR, $env:CUDA_CACHE_PATH, $env:TEMP -Force | Out-Null

Set-Location -LiteralPath $researchRoot
$lock = [IO.File]::Open((Join-Path $runnerRoot 'nf5_running.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
try {
    if ($VerifyOnly) {
        & $python -X utf8 -u -m runs.neurofield_v5.run_suite verify @Tasks
    } else {
        $seedArgs = @('--seeds') + ($Seeds | ForEach-Object { [string]$_ })
        & $python -X utf8 -u -m runs.neurofield_v5.run_suite screen @Tasks @seedArgs --no-report
    }
    $code = $LASTEXITCODE
} finally {
    $lock.Dispose()
}
exit $code
