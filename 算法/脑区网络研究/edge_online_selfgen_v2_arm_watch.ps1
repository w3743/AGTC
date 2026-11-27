$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $study = 'runs/edge_online_selfgen_v2'
    $remote = 'wangj@192.168.5.38'
    $nativeRoot = 'E:\pioneerd\freetopo\edge_online_selfgen_v2\formal'
    $transferRoot = 'E:/pioneerd/freetopo/edge_online_selfgen_v2/formal'
    foreach ($seed in 0..2) {
        $marker = "$nativeRoot\stage0_seed${seed}_model3.json"
        $ready = $false
        for ($attempt = 0; $attempt -lt 90; ++$attempt) {
            $status = ssh -o BatchMode=yes -o ConnectTimeout=8 $remote "if exist $marker echo READY"
            if ($LASTEXITCODE -eq 0 -and $status -contains 'READY') {
                $ready = $true
                break
            }
            Start-Sleep -Seconds 20
        }
        if (-not $ready) { throw "Seed $seed checkpoint set did not become available" }
        scp "${remote}:$transferRoot/stage0_seed${seed}_model*.*" "$study/"
        if ($LASTEXITCODE -ne 0) { throw "Seed $seed checkpoint transfer failed" }
        python -B edge_online_selfgen_v2_run.py --root $study --bench "$study/edge_online_selfgen_v2_bench_arm" `
            --platform arm --seeds $seed --resume
        if ($LASTEXITCODE -ne 0) { throw "Seed $seed ARM64 benchmark failed" }
    }
} finally {
    Pop-Location
}
