# Starts the MultiChain audit node and the Ollama server, both with all data on D:.
#   . .\env.ps1 ; .\start-services.ps1
$root = $PSScriptRoot   # the folder this script is in, so it works on any drive or computer
$mcData = "$root\data\multichain"
$ollamaExe = "$root\tools\ollama\ollama.exe"

if (-not (Get-Process multichaind -ErrorAction SilentlyContinue)) {
    Start-Process -WindowStyle Hidden -FilePath "$root\tools\multichain\multichaind.exe" `
        -ArgumentList "medgov-audit", "-datadir=$mcData", "-rpcallowip=127.0.0.1", "-rpcbind=127.0.0.1", "-txindex=0" `
        -RedirectStandardOutput "$mcData\node.log" -RedirectStandardError "$mcData\node.err.log"
    Start-Sleep -Seconds 4
    if (Get-Process multichaind -ErrorAction SilentlyContinue) { Write-Host "MultiChain node started (data: $mcData)" }
    else { Write-Host "MultiChain node FAILED to start:" -ForegroundColor Red; Get-Content "$mcData\node.err.log" -Tail 5 }
} else { Write-Host "MultiChain node already running" }

if (Test-Path $ollamaExe) {
    if (-not (Get-Process ollama -ErrorAction SilentlyContinue)) {
        # Ollama keeps its identity key in %USERPROFILE%\.ollama; point it at D: for this process only.
        $env:OLLAMA_MODELS = "$root\.cache\ollama-models"
        $env:OLLAMA_HOST = "127.0.0.1:11434"
        $env:OLLAMA_NO_CLOUD = "1"          # no cloud-hosted models: prompts must never leave this machine
        $env:TEMP = "$root\.cache\tmp"; $env:TMP = "$root\.cache\tmp"
        $env:LOCALAPPDATA = "$root\.cache\ollama-home"
        $savedProfile = $env:USERPROFILE
        $env:USERPROFILE = "$root\.cache\ollama-home"
        Start-Process -WindowStyle Hidden -FilePath $ollamaExe -ArgumentList "serve" `
            -RedirectStandardOutput "$root\.cache\ollama-home\serve.log" -RedirectStandardError "$root\.cache\ollama-home\serve.err.log"
        $env:USERPROFILE = $savedProfile
        Write-Host "Ollama server started (models: $env:OLLAMA_MODELS)"
    } else { Write-Host "Ollama already running" }
} else { Write-Host "Ollama not found at $ollamaExe" }
