<#
.SYNOPSIS
  One-click rollback to the original official Strata Desktop model config.
#>
param(
    [string]$ConfigPath = ""
)

$ErrorActionPreference = "Stop"
$strataRoot = Join-Path $env:LOCALAPPDATA "Strata"
$installDir = Join-Path $strataRoot "install"
$backupDir = Join-Path $strataRoot "backups\q4_lite-4090"

if (-not $ConfigPath) {
    $cands = Get-ChildItem -Path $installDir -Filter "strata-qwen4-35b-a3b-*.json" -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -notlike "*.bak" }
    if (-not $cands) { throw "No Qwen4 config found in $installDir" }
    $ConfigPath = ($cands | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName
}

$cfgLeaf = Split-Path -Leaf $ConfigPath
$origBak = Join-Path $backupDir "$cfgLeaf.orig"
if (-not (Test-Path $origBak)) {
    throw "Original backup not found at $origBak"
}

Copy-Item -Force $origBak $ConfigPath
Write-Host "[OK] Restored original Strata config from: $origBak" -ForegroundColor Green
Write-Host "Unload & reload the model in Strata Desktop to return to the official signed engine." -ForegroundColor Yellow
