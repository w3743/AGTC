param([Parameter(Mandatory)][ValidateSet("arm", "x86")][string]$Platform)
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$reportDir = if ($Platform -eq "arm") { "runs/edge_scale_v1" } else { "." }
$rawDir = "$reportDir/edge_scale_v1_raw"
$report = @()
foreach ($seed in 2..0) {
    foreach ($model in 1..0) {
        $tag = "s${seed}_m${model}"
        $weights = "$rawDir/stage0_$tag.bin"
        $raw = "$rawDir/timing_${Platform}_repeat_$tag.ns"
        if ($Platform -eq "arm") {
            $json = wsl.exe --exec taskset -c 0 "$reportDir/edge_scale_v1_bench_arm" bench $weights $raw $seed 3
        } else {
            $json = & "$reportDir/edge_scale_v1_bench_x86.exe" bench $weights $raw $seed 3
        }
        if ($LASTEXITCODE -ne 0) { throw "$Platform repeat failed for $tag" }
        $report += $json | ConvertFrom-Json
        Write-Output "$Platform REPEAT COMPLETE $tag"
    }
}
$report | ConvertTo-Json -Depth 10 | Set-Content -Encoding ASCII -LiteralPath "$rawDir/${Platform}_repeat.json"
