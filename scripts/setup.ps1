# One-time setup on Windows. From the repo folder run:
#   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
# It makes a virtual environment in .venv, installs roborcv there with its test tools, and runs the tests.
Set-Location (Split-Path $PSScriptRoot -Parent)
if (-not (Test-Path .venv\Scripts\python.exe)) {
    if (Get-Command py -ErrorAction SilentlyContinue) { py -3 -m venv .venv } else { python -m venv .venv }
    if (-not (Test-Path .venv\Scripts\python.exe)) {
        Write-Error "Could not make .venv. Install Python 3.10 or newer from python.org (tick 'Add python.exe to PATH'), then run this again."
        exit 1
    }
}
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -e ".[dev]"
if ($LASTEXITCODE) { Write-Error "Installing roborcv failed (see above)."; exit 1 }
.\.venv\Scripts\python -m pytest -q
if ($LASTEXITCODE) { Write-Error "Some tests failed (see above)."; exit 1 }
Write-Host "Ready. Run roborcv as .\.venv\Scripts\roborcv, or activate the environment with .\.venv\Scripts\Activate.ps1"
