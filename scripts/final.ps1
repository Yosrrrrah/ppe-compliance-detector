param(
    [switch]$SkipRegistry
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "Project virtual environment not found. Create .venv and install requirements-dev.txt."
}

Push-Location $root
try {
    $finalizerArgs = @()
    if ($SkipRegistry) {
        $finalizerArgs += "--skip-registry"
    }
    & $python -m scripts.finalize_after_training @finalizerArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Finalization failed with exit code $LASTEXITCODE."
    }
}
finally {
    Pop-Location
}
