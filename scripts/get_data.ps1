# Runs the data download until nothing is missing, restarting it after a stop.
Set-Location (Split-Path -Parent $PSScriptRoot)
$env:PYTHONPATH = "src"
do {
    python -u -m owcc.fetch
    if ($LASTEXITCODE -eq 0 -or $LASTEXITCODE -eq 2) { break }
    Start-Sleep -Seconds 60
} while ($true)
