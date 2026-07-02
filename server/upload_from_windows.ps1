param(
    [Parameter(Mandatory = $true)]
    [string]$Server,
    [string]$RemoteRoot = "/data/asr",
    [string]$LocalRoot = "H:\speech",
    [switch]$UploadWheelhouse
)

$ErrorActionPreference = "Stop"

$packageDir = Join-Path $LocalRoot "server_upload"
$codeArchive = Join-Path $packageDir "asr_project_code.tar.gz"
New-Item -ItemType Directory -Force -Path $packageDir | Out-Null

Write-Host "[1/5] Packing project code..."
if (Test-Path $codeArchive) {
    Remove-Item -LiteralPath $codeArchive -Force
}
tar `
    --exclude "speech_recognition_system/tmp_*" `
    --exclude "speech_recognition_system/checkpoints" `
    --exclude "speech_recognition_system/__pycache__" `
    --exclude "speech_recognition_system/src/speech_recognition/__pycache__" `
    --exclude "speech_recognition_system/scripts/__pycache__" `
    -czf $codeArchive `
    -C $LocalRoot `
    speech_recognition_system

Write-Host "[2/5] Creating remote directories..."
ssh $Server "mkdir -p $RemoteRoot/project $RemoteRoot/dataset/aishell $RemoteRoot/dataset/librispeech $RemoteRoot/logs $RemoteRoot/wheelhouse"

Write-Host "[3/5] Uploading project code..."
scp $codeArchive "${Server}:$RemoteRoot/project/"
ssh $Server "cd $RemoteRoot/project && tar -xzf asr_project_code.tar.gz && rm -f asr_project_code.tar.gz"

Write-Host "[4/5] Uploading datasets. This can take a long time..."
scp -r "$LocalRoot\dataset\aishell\data_aishell" "${Server}:$RemoteRoot/dataset/aishell/"
scp -r "$LocalRoot\dataset\librispeech\LibriSpeech" "${Server}:$RemoteRoot/dataset/librispeech/"

if ($UploadWheelhouse) {
    Write-Host "[5/5] Uploading wheelhouse..."
    scp -r "$packageDir\wheelhouse\*" "${Server}:$RemoteRoot/wheelhouse/"
} else {
    Write-Host "[5/5] Skipping wheelhouse upload. Use -UploadWheelhouse if the server has no Python packages."
}

Write-Host "Upload finished."
Write-Host "Remote project: $RemoteRoot/project/speech_recognition_system"
