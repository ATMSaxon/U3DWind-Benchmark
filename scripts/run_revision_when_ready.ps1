# Launch this ONCE from an RDP session (survives ssh jitter and RDP
# disconnects, as long as the session is disconnected, not signed out).
# Waits for the prep pipeline (conversion + index, driven over ssh) to write
# its readiness marker, then runs the 45-job training driver on GPUs 0-6.
# The driver is idempotent: rerunning this script skips finished jobs.
$bench = "D:\zhoushixiong\laat_benchmarks"
$flag  = "$bench\cache\PREP_DONE.flag"

Write-Output "waiting for $flag (prep progress: logs\revision\prep_*.log)"
while (-not (Test-Path $flag)) { Start-Sleep -Seconds 60 }
Write-Output "prep ready ($(Get-Content $flag)), starting training driver"
& powershell -ExecutionPolicy Bypass -File "$bench\run_revision_ie144.ps1"
Write-Output "training driver finished, exit code $LASTEXITCODE"
