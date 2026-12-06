Installation
============

Quick install (recommended):

- On macOS / Linux / WSL:

```bash
bash scripts/install.sh
```

- On Windows PowerShell (optionally create a venv):

```powershell
.\scripts\install.ps1 -UseVenv
```

- On Windows CMD:

```cmd
scripts\install.bat
```

Manual (create and activate virtual environment):

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell
. .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
