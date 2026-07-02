param(
    [string]$Python = "python",
    [string]$OutputDir = "H:\speech\server_upload\wheelhouse"
)

$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

$pythonRequirements = "H:\speech\speech_recognition_system\server\requirements_python_server.txt"

& $Python -m pip download `
    --dest $OutputDir `
    --platform linux_x86_64 `
    --python-version 310 `
    --implementation cp `
    --abi cp310 `
    --only-binary=:all: `
    --index-url https://download.pytorch.org/whl/cu124 `
    torch==2.6.0+cu124 `
    torchaudio==2.6.0+cu124

& $Python -m pip download `
    --dest $OutputDir `
    --platform manylinux2014_x86_64 `
    --python-version 310 `
    --implementation cp `
    --abi cp310 `
    --only-binary=:all: `
    -r $pythonRequirements

Write-Host "Linux wheelhouse prepared at: $OutputDir"
