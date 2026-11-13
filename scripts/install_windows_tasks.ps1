# Registers two Task Scheduler tasks for the current user (only while signed in):
#   papertrade-scheduler  starts at sign-in and is re-launched every 10 min if it died
#   papertrade-backup     daily SQLite backup at 10:30
# Re-run to update; -Uninstall removes both. Does not start anything.
# -Restart stops the scheduler (the task AND its python process) and starts it again, e.g. after a code update.
param([switch]$Uninstall, [switch]$Restart)
$ErrorActionPreference = 'Stop'
$names = 'papertrade-scheduler', 'papertrade-backup'

# Stop-ScheduledTask only kills the PowerShell wrapper; the python scheduler keeps running, so kill it too.
function Get-SchedulerProcs { @(Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Where-Object { $_.CommandLine -like '*papertrade scheduler*' }) }
function Stop-SchedulerProcs {
    Get-SchedulerProcs | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    $deadline = (Get-Date).AddSeconds(10)
    while ((Get-SchedulerProcs).Count -gt 0 -and (Get-Date) -lt $deadline) { Start-Sleep -Milliseconds 500 }
    if ((Get-SchedulerProcs).Count -gt 0) { Write-Warning 'A scheduler python process is still running.' }
}

if ($Uninstall) {
    foreach ($n in $names) { Unregister-ScheduledTask -TaskName $n -Confirm:$false -ErrorAction SilentlyContinue }
    Stop-SchedulerProcs
    Write-Host 'Removed.'
    return
}

if ($Restart) {
    Stop-ScheduledTask -TaskName $names[0] -ErrorAction SilentlyContinue
    Stop-SchedulerProcs
    Start-ScheduledTask -TaskName $names[0]
    Start-Sleep -Seconds 3
    $pids = (Get-SchedulerProcs | ForEach-Object { $_.ProcessId }) -join ', '
    Write-Host "Restarted. Scheduler python pid(s): $pids"
    return
}

$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$py = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) { throw "Not found: $py (run scripts\setup.py first)" }

$me = "$env:USERDOMAIN\$env:USERNAME"
$principal = New-ScheduledTaskPrincipal -UserId $me -LogonType Interactive -RunLevel Limited
$common = @{ AllowStartIfOnBatteries = $true; DontStopIfGoingOnBatteries = $true; StartWhenAvailable = $true }

# Scheduler: never two copies (IgnoreNew); the repeating trigger relaunches it after a crash.
$action = New-ScheduledTaskAction -Execute 'powershell.exe' -WorkingDirectory $root -Argument (
    "-NoProfile -WindowStyle Hidden -Command `"& '$py' -m papertrade scheduler`"")
$triggers = @(
    (New-ScheduledTaskTrigger -AtLogOn -User $me),
    (New-ScheduledTaskTrigger -Once -At (Get-Date) -RepetitionInterval (New-TimeSpan -Minutes 10) -RepetitionDuration (New-TimeSpan -Days 3650))
)
$settings = New-ScheduledTaskSettingsSet @common -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
Register-ScheduledTask -TaskName $names[0] -Action $action -Trigger $triggers -Settings $settings -Principal $principal -Force | Out-Null

# Backup: scripts\backup_db.py, launched via hidden powershell so no console window flashes.
$action = New-ScheduledTaskAction -Execute 'powershell.exe' -WorkingDirectory $root -Argument (
    "-NoProfile -WindowStyle Hidden -Command `"& '$py' '$root\scripts\backup_db.py'`"")
$settings = New-ScheduledTaskSettingsSet @common -ExecutionTimeLimit (New-TimeSpan -Hours 1)
Register-ScheduledTask -TaskName $names[1] -Action $action -Trigger (New-ScheduledTaskTrigger -Daily -At '10:30') -Settings $settings -Principal $principal -Force | Out-Null

Get-ScheduledTask papertrade-* | Get-ScheduledTaskInfo | Format-Table TaskName, LastRunTime, LastTaskResult, NextRunTime
Write-Host 'Start it now with: Start-ScheduledTask papertrade-scheduler'
