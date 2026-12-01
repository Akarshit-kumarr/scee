# SCEE launcher (Windows PowerShell)
#   .\run.ps1            start the server
#   .\run.ps1 -Seed      reset and reseed the demo data first
#   .\run.ps1 -Test      run the test suite instead
param(
    [switch]$Seed,
    [switch]$Test,
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example" -ForegroundColor Green
}

# Use the project's virtualenv if present; the system Python has no dependencies.
$python = "python"
if (Test-Path ".venv\Scripts\python.exe") { $python = ".venv\Scripts\python.exe" }

if ($Test) {
    & $python -m pytest
    exit $LASTEXITCODE
}

if ($Seed) {
    Remove-Item "scee.db*" -Force -ErrorAction SilentlyContinue
    & $python -m scee.data.seed
}

Write-Host ""
Write-Host "  SCEE starting on http://127.0.0.1:$Port" -ForegroundColor Cyan
Write-Host "  Sign in: student01@niu.edu.in / akarshit@niu.edu.in / admin@niu.edu.in" -ForegroundColor Gray
Write-Host "  Password: scee12345" -ForegroundColor Gray
Write-Host ""

& $python -m uvicorn scee.main:app --host 127.0.0.1 --port $Port --reload
