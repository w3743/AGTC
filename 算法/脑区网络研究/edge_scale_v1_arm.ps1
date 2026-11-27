$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$reportDir = "runs/edge_scale_v1"
$rawDir = "$reportDir/edge_scale_v1_raw"
$report = @()
$before = @(
    wsl.exe --exec uname -a
    wsl.exe --exec sh -lc 'head -10 /proc/cpuinfo; cat /proc/loadavg; test ! -r /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq || cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq'
)
foreach ($seed in 0..2) {
    foreach ($model in 0..4) {
        $name = "s${seed}_m${model}"
        $json = wsl.exe --exec taskset -c 0 "$reportDir/edge_scale_v1_bench_arm" bench "$rawDir/stage0_$name.bin" "$rawDir/timing_arm_$name.ns" $seed 3
        if ($LASTEXITCODE -ne 0) { throw "ARM benchmark failed for $name" }
        $report += $json | ConvertFrom-Json
        Write-Output "ARM COMPLETE $name"
    }
}
$report | ConvertTo-Json -Depth 10 | Set-Content -Encoding ASCII -LiteralPath "$rawDir/arm.json"
$after = wsl.exe --exec cat /proc/loadavg
@("Pinned to WSL vCPU 0 with taskset", $before, "Final load average", $after) |
    ForEach-Object { $_ } | Set-Content -Encoding UTF8 -LiteralPath "$rawDir/arm_host.txt"
