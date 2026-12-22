# Stops every running SENTINELAI backend (any copy of the project), so the right one opens next.
$procs = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -like '*sentinel_runtime.launch*' }
foreach ($p in $procs) { Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue }
if ($procs) { Write-Host "Closed $(@($procs).Count) running SENTINELAI process(es)." } else { Write-Host "SENTINELAI was not running." }
