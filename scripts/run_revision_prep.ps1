# Revision campaign bootstrap: bridge the archival int16 corpus into the
# benchmark schema, rebuild the index, then hand off to the training driver.
# Idempotent end to end: the converter skips existing outputs, the index
# rebuild is cheap, and run_revision_ie144.ps1 skips finished jobs.
# Continue, not Stop: python progress bars (tqdm) write to stderr, and under
# Stop the 2>&1 | Tee-Object pipeline turns that into a terminating error.
# Failure detection relies on the explicit $LASTEXITCODE checks below.
$ErrorActionPreference = "Continue"
$py    = "C:\Users\zhoushixiong\miniconda3\envs\laat\python.exe"
$code  = "D:\zhoushixiong\laat_benchmarks\code"
$bench = "D:\zhoushixiong\laat_benchmarks"
$inRoot  = "D:\zhoushixiong\laat_v2\runs\shanghai"
$outRoot = "$bench\data\shanghai_bench"
$logDir  = "$bench\logs\revision"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

Set-Location $code

Write-Output "[prep] 1/5 int16 -> benchmark schema conversion (factor 4)"
& $py data\nc_int16_to_bench.py --batch --in-root $inRoot --out-root $outRoot `
    --factor 4 --workers 6 2>&1 | Tee-Object -FilePath "$logDir\prep_convert.log"
if ($LASTEXITCODE -ne 0) { throw "conversion failed, rerun this script to retry stragglers" }

Write-Output "[prep] 2/5 rebuild shanghai index from converted corpus"
& $py data\build_index.py --root $outRoot --out "$bench\cache\shanghai_index.json" `
    --sample-stats 32 2>&1 | Tee-Object -FilePath "$logDir\prep_index.log"
if ($LASTEXITCODE -ne 0) { throw "index build failed" }

Write-Output "[prep] 3/5 attach full-res label paths for task 2"
& $py data\attach_fullres.py --index "$bench\cache\shanghai_index.json" `
    --bench-root $outRoot --fullres-root $inRoot 2>&1 | Tee-Object -FilePath "$logDir\prep_fullres.log"
if ($LASTEXITCODE -ne 0) { throw "attach_fullres failed" }

# T4-02 / H2: the shipped Task 4 cache was produced by a label generator that
# no longer exists in the tree, and Task4Dataset now refuses to load it (the
# label_schema_version stamp does not match), so every Task 4 number has to be
# regenerated from the current data/task4_sites.py. The stale cache is deleted
# rather than overwritten: a rebuild that skipped a slot would otherwise leave
# retired .pt payloads sitting next to fresh ones behind one manifest.
# The merged Shanghai + Hong Kong index is preferred because the CC split holds
# out Hong Kong; the Shanghai-only index is the fallback and yields no CC column.
Write-Output "[prep] 4/5 rebuild the Task 4 vertiport cache"
$t4Cache  = "$bench\cache\task4"
$t4Index  = "$bench\cache\sh_hk_index.json"
if (-not (Test-Path $t4Index)) {
    Write-Output "[prep] WARNING: $t4Index not found, falling back to the Shanghai-only index; the CC split will have no held-out city."
    $t4Index = "$bench\cache\shanghai_index.json"
}
if (Test-Path $t4Cache) {
    Write-Output "[prep] deleting the stale Task 4 cache at $t4Cache"
    Remove-Item -Recurse -Force $t4Cache
}
# Default wind rose is uniform (city-neutral). The Shanghai-climatology
# sensitivity variant is built into a separate directory with --wind-rose
# shanghai so the two caches can never be confused for one another.
& $py data\task4_sites.py --index $t4Index --out $t4Cache `
    --n-sites 200 --seed 0 --workers 6 --wind-rose uniform `
    2>&1 | Tee-Object -FilePath "$logDir\prep_task4_sites.log"
if ($LASTEXITCODE -ne 0) { throw "task4 cache rebuild failed" }
if (-not (Test-Path "$t4Cache\task4_manifest.json")) { throw "task4 cache rebuild wrote no manifest" }

# Training is deliberately NOT chained here: this script runs inside an ssh
# session, and ssh-spawned children die on disconnect. The 45-job driver is
# launched separately from an RDP session (run_revision_when_ready.ps1),
# gated on the marker written below.
Write-Output "[prep] 5/5 prep complete, writing readiness marker"
Get-Date -Format o | Out-File -FilePath "$bench\cache\PREP_DONE.flag" -Encoding ascii
Write-Output "[prep] marker written; launch training from RDP via scripts\run_revision_when_ready.ps1"
