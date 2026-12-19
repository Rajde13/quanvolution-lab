# Dot-source once per terminal:  . .\scripts\dev.ps1
# Keeps the large Python environment and data caches outside OneDrive.
$env:UV_PROJECT_ENVIRONMENT = Join-Path $HOME ".venvs\quanvlab"
$env:QUANVLAB_DATA = Join-Path $HOME ".cache\quanvlab"
Write-Host "quanvlab env: $env:UV_PROJECT_ENVIRONMENT"
Write-Host "quanvlab data: $env:QUANVLAB_DATA"
