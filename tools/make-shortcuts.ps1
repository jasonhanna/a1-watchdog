# Creates "A1 Watchdog" shortcuts on the Desktop and in the Start Menu.
# Re-run any time (overwrites). Remove by deleting the two .lnk files.
$proj   = Split-Path -Parent $PSScriptRoot
$target = Join-Path $env:USERPROFILE ".venvs\a1-watchdog\Scripts\pythonw.exe"
$icon   = Join-Path $proj "assets\a1-watchdog.ico"
$shell  = New-Object -ComObject WScript.Shell
foreach ($dir in @([Environment]::GetFolderPath("Desktop"), [Environment]::GetFolderPath("Programs"))) {
    $lnk = $shell.CreateShortcut((Join-Path $dir "A1 Watchdog.lnk"))
    $lnk.TargetPath       = $target
    $lnk.Arguments        = "-m watchdog app"
    $lnk.WorkingDirectory = $proj
    $lnk.IconLocation     = $icon
    $lnk.Description      = "Bambu A1 watchdog: status, camera, failure alerts"
    $lnk.Save()
    Write-Output "created $($lnk.FullName)"
}
