Param(
    [switch]$UseVenv
)

if ($UseVenv) {
    python -m venv .venv
    Write-Output "Activating .venv (you may need to run: . .\.venv\Scripts\Activate.ps1)"
    . .\.venv\Scripts\Activate.ps1
}

python -m pip install --upgrade pip
pip install -r requirements.txt
