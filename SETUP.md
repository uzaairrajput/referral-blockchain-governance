# Setting up MedGov Agent on a new computer

This zip contains source code only. Keys, the database, the ledger, models and datasets are **not** included (they are private or large), so each machine creates its own. Windows + PowerShell is assumed. Run everything from the unzipped folder.

## 1. Python environment (Python 3.12)

```powershell
cd <unzipped folder>
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install transformers torch huggingface_hub     # for BioBERT + meaning-based symptom matching
```

If PowerShell blocks the activation script: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

## 2. Load settings and download the NLP models (~1 GB, saved under `.cache\`)

```powershell
. .\env.ps1
$env:HF_HUB_OFFLINE = "0"     # allow this one download
python -c "from huggingface_hub import snapshot_download as d; [d(r) for r in ['alvaroalon2/biobert_diseases_ner','sentence-transformers/all-MiniLM-L6-v2']]"
$env:HF_HUB_OFFLINE = "1"
```

## 3. Create demo users and train the model, then run the tests

```powershell
python -m medgov.cli init-demo          # prints API keys ONCE; save them
python -m medgov.cli add-user teacher auditor
python -m medgov.cli evaluate           # ~2 min: cross-validation + end-to-end tests
python -m pytest tests -p no:cacheprovider
```

## 4. Start the web app

```powershell
python -m medgov.cli serve              # open http://127.0.0.1:8000/ and paste an API key
```

The chat, accuracy, governance and audit tabs all work at this point. Without the optional services below, replies use a fixed template and the audit chain stays local.

## 5. Optional: local LLM (Ollama) and MultiChain blockchain

**Ollama**
1. Download `ollama-windows-amd64.zip` from https://github.com/ollama/ollama/releases and unzip it into `tools\ollama\`.
2. Run `.\start-services.ps1`, then `.\tools\ollama\ollama.exe pull llama3.2:3b` (2 GB).

**MultiChain 2.3.3**
1. Download it from https://www.multichain.com/download-community/ and unzip it into `tools\multichain\`.
2. Create the chain and the audit stream once:

```powershell
$d = "-datadir=$PWD\data\multichain"; New-Item -ItemType Directory -Force data\multichain | Out-Null
.\tools\multichain\multichain-util.exe create medgov-audit $d -default-rpc-port=6820 -default-network-port=6821 -anyone-can-connect=false
.\start-services.ps1
.\tools\multichain\multichain-cli.exe medgov-audit $d create stream audit false
.\tools\multichain\multichain-cli.exe medgov-audit $d subscribe audit
```

After that, the daily start is:

```powershell
. .\env.ps1 ; .\start-services.ps1 ; python -m medgov.cli serve
```

## Notes

- Set `CRISIS_LINE` in `env.ps1` to the emergency or crisis number for your country.
- Real MIMIC-IV data needs your own PhysioNet credentialed access and must never be shared (see README, "MIMIC-IV v3.1").
- See `README.md` for the architecture, the HIPAA/GDPR rules and the evaluation results.
