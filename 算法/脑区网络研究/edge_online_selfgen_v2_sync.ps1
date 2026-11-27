$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $study = 'runs/edge_online_selfgen_v2'
    $remote = 'wangj@192.168.5.38'
    $project = 'E:/pioneerd/freetopo/edge_online_selfgen_v2'
    $formal = "$project/formal"
    $remoteFiles = @(
        "$formal/stage0_seed*_model*.*", "$formal/stage0_eval_*.json", "$formal/growth_seed*.ftbin",
        "$formal/growth_seed?.bin", "$formal/x86_live_*", "$formal/platform_x86.json",
        "$formal/edge_online_selfgen_v2_training_distribution.json",
        "$project/formal_train.log", "$project/formal_x86.log", "$project/edge_online_selfgen_v2_bench_x86.exe"
    ) | ForEach-Object { "${remote}:$_" }
    scp $remoteFiles "$study/"
    if ($LASTEXITCODE -ne 0) { throw 'Remote benchmark transfer failed' }

    $source = @(Get-ChildItem -File -Name 'edge_online_selfgen_v2_*')
    scp $source "${remote}:$project/"
    if ($LASTEXITCODE -ne 0) { throw 'Source synchronization failed' }
    $arm = @(Get-ChildItem -File -Path $study -Filter 'arm_live_*' | ForEach-Object { "$study/$($_.Name)" })
    if ($arm.Count -ne 48) { throw 'Expected 24 ARM64 metrics files and 24 timing arrays' }
    $armEval = @(Get-ChildItem -File -Path $study -Filter 'arm_stage0_eval_*.json' | ForEach-Object { "$study/$($_.Name)" })
    scp $arm $armEval "$study/platform_arm.json" "$study/gate_arm_pass.json" "$study/edge_online_selfgen_v2_gpu_sample.json" "${remote}:$formal/"
    if ($LASTEXITCODE -ne 0) { throw 'ARM64 benchmark transfer failed' }

    ssh -o BatchMode=yes $remote 'cd /d E:\pioneerd\freetopo\edge_online_selfgen_v2 && ..\.venv\Scripts\python.exe -B edge_online_selfgen_v2_report.py --root formal'
    if ($LASTEXITCODE -ne 0) { throw 'Report rendering failed' }
    $outputs = @('README.md', 'edge_online_selfgen_v2_results.png', 'edge_online_selfgen_v2_acceptance.json', 'topology_null.json')
    $reportFiles = $outputs | ForEach-Object { "${remote}:$formal/$_" }
    scp $reportFiles "$study/"
    if ($LASTEXITCODE -ne 0) { throw 'Report transfer failed' }
} finally {
    Pop-Location
}
