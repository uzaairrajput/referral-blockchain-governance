# Starts the referral-governance project (separate from D:\blockchain-implementation).
#   .\start-referral.ps1      -> MultiChain "referral-gov" on 6830 + web console on http://127.0.0.1:8100/
$root = $PSScriptRoot
$mc = "$root\data\multichain"
$env:TEMP = "$root\.cache\tmp"; $env:TMP = $env:TEMP; $env:JOBLIB_TEMP_FOLDER = $env:TEMP
$env:PIP_CACHE_DIR = "$root\.cache\pip"
Set-Location $root

$running = Get-CimInstance Win32_Process -Filter "Name='multichaind.exe'" | Where-Object { $_.CommandLine -like '*referral-gov*' }
if (-not $running) {
    Start-Process -WindowStyle Hidden -FilePath "$root\tools\multichain\multichaind.exe" `
        -ArgumentList "referral-gov", "-datadir=$mc", "-rpcallowip=127.0.0.1", "-rpcbind=127.0.0.1", "-txindex=0" `
        -RedirectStandardOutput "$mc\node.log" -RedirectStandardError "$mc\node.err.log"
    Start-Sleep -Seconds 4
    Write-Host "referral-gov node started (port 6830)"
} else { Write-Host "referral-gov node already running" }

& "$root\.venv\Scripts\python.exe" -m referral.api
