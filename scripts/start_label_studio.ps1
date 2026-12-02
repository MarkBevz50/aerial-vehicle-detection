# Launch Label Studio from .venv-ls with local file serving rooted at the repo,
# so frames under data/frames/ can be imported as local files.
# The API token is never stored in files: later scripts read it from $env:LABEL_STUDIO_API_KEY.
#
# Usage (from anywhere):  powershell -ExecutionPolicy Bypass -File scripts\start_label_studio.ps1 [-Port 8080]
param([int]$Port = 8080)
$ErrorActionPreference = 'Stop'

$repo = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $repo '.venv-ls\Scripts\label-studio.exe'
if (-not (Test-Path $exe)) { throw "label-studio not found at $exe (create .venv-ls first)" }

$env:LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED = 'true'
$env:LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT = $repo

Write-Host "Label Studio: http://localhost:$Port  (local files root: $repo)"
& $exe start --port $Port --no-browser
