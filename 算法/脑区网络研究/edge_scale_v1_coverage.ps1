$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$rawDir = "edge_scale_v1_raw"
$report = @()
foreach ($seed in 0..2) {
    foreach ($stream in @($seed, (10 + $seed))) {
        foreach ($policy in @("fixed", "coverage")) {
            $output = & ".\edge_scale_v1_diagnostics_x86.exe" "$rawDir/stage0_s${seed}_m0.bin" $stream $policy
            if ($LASTEXITCODE -ne 0) { throw "Coverage audit failed for checkpoint $seed and stream $stream" }
            $row = $output | ConvertFrom-Json
            $row | Add-Member -NotePropertyName checkpoint_seed -NotePropertyValue $seed
            $report += $row
        }
    }
}
$report | ConvertTo-Json -Depth 10 | Set-Content -Encoding ASCII -LiteralPath "$rawDir/coverage_audit.json"
