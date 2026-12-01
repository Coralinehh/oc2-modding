<#
.SYNOPSIS
    Launch several Overcooked! 2 instances on this machine for RL training.

.DESCRIPTION
    Instance k (k = 0, 1, ...) gets RLBridge port BasePort + k through the OC2RL_PORT environment
    variable (all instances share BepInEx\config\OC2Modding.cfg, so the port cannot come from there).
    Instances start windowed at a small resolution and a few seconds apart.

    Requirements:
      - the line "single-instance=" removed from Overcooked2_Data\boot.config (Unity otherwise just
        focuses the running game and quits)
      - for a trainer on another machine: RLBridgeAddress = 0.0.0.0 in OC2Modding.cfg [RL], and the
        ports allowed through the Windows firewall

    Saves are AES-encrypted with a key derived from GlobalSave.GetUniqueId(). Signed in to Epic
    (launched from the Epic launcher) that is EpicAccountId.ToString(), which the EOS SDK does not
    override, so it is the type name "Epic.OnlineServices.EpicAccountId" for every account (not
    the account ID). Started directly, it falls back to the device ID and saves copied from the
    account folder look corrupted. This script passes -sguid:Epic.OnlineServices.EpicAccountId so
    direct launches use the same key (see -SaveGuid). Pair it with RLSaveDirectory in
    OC2Modding.cfg [RL] so every launch also uses the same save folder.

    After launch, in EACH window: join both local players, enter the world map, pick Survival.
    Then put the printed [[games]] entries into rl\games.toml on the trainer machine.

.PARAMETER SaveGuid
    Save encryption key passed as -sguid:<value>. Default: the key Epic-launched games use.
    Pass "none" to launch without it (the game then uses this machine's device ID).

.EXAMPLE
    .\scripts\launch_games.ps1 -Count 3
    .\scripts\launch_games.ps1 -Count 2 -BasePort 15780 -Width 640 -Height 360
#>
param(
    [int]$Count = 2,
    [int]$BasePort = 15777,
    [string]$GameDir = "C:\Program Files\Epic Games\Overcooked2",
    [int]$Width = 960,
    [int]$Height = 540,
    [int]$DelaySeconds = 8,
    [string]$SaveGuid = "Epic.OnlineServices.EpicAccountId"
)

$exe = Join-Path $GameDir "Overcooked2.exe"
$bootConfig = Join-Path $GameDir "Overcooked2_Data\boot.config"
if (-not (Test-Path $exe)) {
    Write-Error "Overcooked2.exe not found in $GameDir"
    exit 1
}
if (Select-String -Path $bootConfig -Pattern '^single-instance=' -Quiet) {
    Write-Error "boot.config still forces a single instance. Remove the line 'single-instance=' from $bootConfig (keep a backup)."
    exit 1
}

$cfg = Join-Path $GameDir "BepInEx\config\OC2Modding.cfg"
$address = "127.0.0.1"
if (Test-Path $cfg) {
    $line = Select-String -Path $cfg -Pattern '^\s*RLBridgeAddress\s*=\s*(\S+)' | Select-Object -First 1
    if ($line) { $address = $line.Matches[0].Groups[1].Value }
}

$gameArgs = @("-screen-fullscreen", "0", "-screen-width", "$Width", "-screen-height", "$Height")
if ($SaveGuid -ne "" -and $SaveGuid -ne "none") {
    $gameArgs = @("-sguid:$SaveGuid") + $gameArgs
}

$entries = @()
for ($k = 0; $k -lt $Count; $k++) {
    $port = $BasePort + $k
    $env:OC2RL_PORT = "$port"   # inherited by the game process started below
    Start-Process -FilePath $exe -WorkingDirectory $GameDir -ArgumentList $gameArgs
    Write-Host "started instance $k on port $port"
    $entries += "[[games]]`nhost = `"<this machine's IP>`"`nport = $port`n"
    if ($k -lt $Count - 1) { Start-Sleep -Seconds $DelaySeconds }   # let BepInEx finish its startup files
}
Remove-Item Env:OC2RL_PORT

Write-Host ""
Write-Host "RLBridge listens on $address (OC2Modding.cfg [RL] RLBridgeAddress)."
if ($address -eq "127.0.0.1") {
    Write-Host "Only a trainer on THIS machine can connect; use host = `"127.0.0.1`" below."
}
Write-Host "In each window: join both players, enter the world map, pick Survival."
Write-Host "rl\games.toml entries:"
Write-Host ""
$entries | ForEach-Object { Write-Host $_ }
