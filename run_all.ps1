# Runs every experiment in dependency order and rebuilds the final report.
# Exp. 3 must run before Exp. 2: it uses the (p, q) that Exp. 3 selects by cross-validation.
# Logs go to results/logs/. Total time on an i5 (12 threads) + RTX 3060: about 1-1.5 hours.
$ErrorActionPreference = "Stop"
$py = "py"
$pyArgs = @("-3.10")
New-Item -ItemType Directory -Force results/logs | Out-Null

$steps = @(
    "tests",
    "experiments/exp1_walk_sanity.py",
    "experiments/exp3_pq_grid.py",
    "experiments/exp2_classification.py",
    "experiments/exp4_link_prediction.py",
    "experiments/exp5_les_miserables.py",
    "experiments/exp6_sampling_speed.py",
    "experiments/exp7_pq_visualization.py",
    "report/build_final_report.py"
)
foreach ($s in $steps) {
    $name = [IO.Path]::GetFileNameWithoutExtension($s)
    Write-Host "=== $s ==="
    if ($s -eq "tests") {
        & $py @pyArgs -m pytest tests -q 2>&1 | Tee-Object -FilePath "results/logs/$name.log"
    } else {
        & $py @pyArgs $s 2>&1 | Tee-Object -FilePath "results/logs/$name.log"
    }
    if ($LASTEXITCODE -ne 0) { throw "$s failed (exit $LASTEXITCODE)" }
}
