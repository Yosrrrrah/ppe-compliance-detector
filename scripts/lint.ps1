$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$flake8 = Join-Path $root ".venv\Scripts\flake8.exe"
$black = Join-Path $root ".venv\Scripts\black.exe"
if (-not (Test-Path $flake8) -or -not (Test-Path $black)) {
    throw "Project lint tools not found. Install requirements-dev.txt in .venv."
}

Push-Location $root
try {
    & $flake8 .
    if ($LASTEXITCODE -ne 0) {
        throw "flake8 failed with exit code $LASTEXITCODE."
    }
    & $black --check .
    if ($LASTEXITCODE -ne 0) {
        throw "black --check failed with exit code $LASTEXITCODE."
    }
}
finally {
    Pop-Location
}
