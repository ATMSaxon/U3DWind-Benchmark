# Transitional stub installed at D:\zhoushixiong\laat_benchmarks\run_revision_ie144.ps1
# (the real driver was renamed to run_revision_ie144_real.ps1).
# Purpose: an orphaned instance of the OLD prep script survives on the server and
# will call this path when its prep finishes. First call (no flag yet) absorbs
# that orphan into the new flow: write the readiness marker, do NOT train.
# Later calls (flag present, i.e. the RDP gate) sanity-check the index and then
# run the real driver.
$bench = "D:\zhoushixiong\laat_benchmarks"
$flag  = "$bench\cache\PREP_DONE.flag"

if (-not (Test-Path $flag)) {
    Get-Date -Format o | Out-File -FilePath $flag -Encoding ascii
    Write-Output "[stub] prep finished; marker written. Training starts only via scripts\run_revision_when_ready.ps1 (RDP)."
    exit 0
}

# Mutex: never run two driver instances (ssh reconnects can otherwise race
# an orphan-surviving driver). Stale locks from dead processes are ignored.
$lock = "$bench\cache\driver.lock"
if (Test-Path $lock) {
    $oldpid = [int](Get-Content $lock -First 1)
    $p = Get-Process -Id $oldpid -ErrorAction SilentlyContinue
    if ($p -and $p.ProcessName -like "powershell*") {
        Write-Output "[stub] driver already running (pid $oldpid), not starting a second instance"
        exit 0
    }
}
$PID | Out-File -FilePath $lock -Encoding ascii

$py = "C:\Users\zhoushixiong\miniconda3\envs\laat\python.exe"
& $py -c "import json; ix=json.load(open(r'D:\zhoushixiong\laat_benchmarks\cache\shanghai_index.json')); s=ix['norm_stats']['std']; assert min(s[:3])>0.01, 'defective norm stats: %r'%s[:3]; assert 'path_fullres' in ix['cases'][0], 'path_fullres missing'; print('[stub] index sanity OK,', len(ix['cases']), 'cases')"
if ($LASTEXITCODE -ne 0) { Write-Output "[stub] INDEX SANITY FAILED, refusing to start training"; exit 1 }

& powershell -ExecutionPolicy Bypass -File "$bench\run_revision_ie144_real.ps1"
$code = $LASTEXITCODE
Remove-Item $lock -ErrorAction SilentlyContinue
exit $code
