param(
    [switch]$Smoke,
    [int[]]$Arms = @(1, 0, 2),
    [int[]]$Seeds = @(0, 1, 2),
    [int]$InterruptAfter = 0
)

$ErrorActionPreference = 'Stop'
$python = 'C:\Users\wangj\AppData\Local\Programs\Python\Python311\python.exe'
$data = 'C:\Users\wangj\agtc_scale16'
Set-Location -LiteralPath $PSScriptRoot
$staged = Join-Path $PSScriptRoot 'reference\neurograph_scale16_v4'
if (Test-Path -LiteralPath (Join-Path $staged 'data.py')) {
    $env:NEUROFIELD_SCALE16_V4 = $staged
}
$env:CUDA_VISIBLE_DEVICES = '0'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:TRITON_CACHE_DIR = Join-Path $PSScriptRoot 'triton_cache'
$env:TORCHINDUCTOR_CACHE_DIR = Join-Path $PSScriptRoot 'inductor_cache'
$env:TEMP = Join-Path $PSScriptRoot 'temp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Path $env:TEMP -Force | Out-Null

$output = if ($Smoke) { 'smoke' } else { 'measurements' }
$options = @('--data', $data, '--output', $output, '--arms') + $Arms + @('--seeds') + $Seeds
if ($Smoke) { $options += '--smoke' }
if ($InterruptAfter) { $options += @('--interrupt-after', $InterruptAfter) }

$lock = [IO.File]::Open((Join-Path $PSScriptRoot 'running.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
try {
    & $python -X utf8 -u run.py @options
    $code = $LASTEXITCODE
} finally {
    $lock.Dispose()
}
exit $code
