# Registers two Task Scheduler tasks for the current user (only while signed in):
#   papertrade-scheduler  starts at sign-in and is re-launched every 10 min if it died
#   papertrade-backup     daily SQLite backup at 10:30
# Re-run to update; -Uninstall removes both. Does not start anything.
param([switch]$Uninstall)
$ErrorActionPreference = 'Stop'
$names = 'papertrade-scheduler', 'papertrade-backup'

if ($Uninstall) {
    foreach ($n in $names) { Unregister-ScheduledTask -TaskName $n -Confirm:$false -ErrorAction SilentlyContinue }
    Write-Host 'Removed.'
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
