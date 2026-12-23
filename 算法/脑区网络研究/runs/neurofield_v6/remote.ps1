param(
    [string[]]$Tasks = @('MQAR-256', 'Patch-CIFAR-10', 'ETTm1-H96'),
    [int[]]$Seeds = @(0),
    [switch]$VerifyOnly
)

$ErrorActionPreference = 'Stop'
$python = if ($env:NEUROFIELD_V6_PYTHON) {
    $env:NEUROFIELD_V6_PYTHON
} else {
    'C:\Users\wangj\AppData\Local\Programs\Python\Python311\python.exe'
}
$researchRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$runnerRoot = Split-Path -Parent (Split-Path -Parent $researchRoot)
$scale16Data = 'C:\Users\wangj\agtc_scale16'
$cache = Join-Path $runnerRoot '.cache\neurofield_v6\windows'

if (-not $VerifyOnly) {
    $datasets = @{
        'Patch-CIFAR-10' = @('cifar-10-python.tar.gz', '.cache\ortho_bench\cifar-10-python.tar.gz')
        'ETTm1-H96' = @('ETTm1.csv', '.cache\axiomnet_public_suite_v1\data\ETTm1.csv')
    }
    foreach ($task in $Tasks) {
        if ($datasets.ContainsKey($task)) {
            $file, $relativePath = $datasets[$task]
            $destination = Join-Path $runnerRoot $relativePath
            if (-not (Test-Path -LiteralPath $destination)) {
                $source = Join-Path $scale16Data $file
                if (-not (Test-Path -LiteralPath $source)) { throw "Missing dataset: $source" }
                New-Item -ItemType Directory -Path (Split-Path -Parent $destination) -Force | Out-Null
                Copy-Item -LiteralPath $source -Destination $destination
            }
        }
    }
}

$env:CUDA_VISIBLE_DEVICES = '0'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONHASHSEED = '0'
$env:NVIDIA_TF32_OVERRIDE = '0'
$env:HF_HUB_OFFLINE = '1'
$env:HF_DATASETS_OFFLINE = '1'
$env:MPLBACKEND = 'Agg'
$env:SDL_VIDEODRIVER = 'dummy'
$env:SDL_AUDIODRIVER = 'dummy'
$env:PYGAME_HIDE_SUPPORT_PROMPT = '1'
$env:TRITON_CACHE_DIR = Join-Path $cache 'triton'
$env:TORCHINDUCTOR_CACHE_DIR = Join-Path $cache 'inductor'
$env:CUDA_CACHE_PATH = Join-Path $cache 'cuda'
$env:TEMP = Join-Path $cache 'temp'
$env:TMP = $env:TEMP
$env:PYTHONPATH = $researchRoot
New-Item -ItemType Directory -Path $env:TRITON_CACHE_DIR, $env:TORCHINDUCTOR_CACHE_DIR, $env:CUDA_CACHE_PATH, $env:TEMP -Force | Out-Null

Push-Location -LiteralPath $researchRoot
try {
    if ($VerifyOnly) {
        & $python -X utf8 -u -m runs.neurofield_v6.run_suite verify @Tasks
    } else {
        $seedArgs = @('--seeds') + ($Seeds | ForEach-Object { [string]$_ })
        & $python -X utf8 -u -m runs.neurofield_v6.run_suite screen @Tasks @seedArgs
    }
    $code = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $code
