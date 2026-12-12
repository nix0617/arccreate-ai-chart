param(
    [switch]$SkipTrain,
    [string]$CudaIndex = "cu124",
    [string]$DatasetDir = "dataset",
    [string]$ConfigName = "arcaea_lora_v32_local_gpu"
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $ScriptDir
$VenvDir = Join-Path $ProjectRoot ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$OsuT5Dir = Join-Path $ProjectRoot "Mapperatorinator-main\osuT5"
$ReqFile = Join-Path $ProjectRoot "requirements.txt"
$DatasetPath = Join-Path $ProjectRoot $DatasetDir
$MetadataPath = Join-Path $ProjectRoot "workspace\data\chart_metadata.parquet"

Write-Host "=== ArcCreate AI Chart Local GPU Setup ($ProjectRoot) ==="

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "Installing uv..."
    irm https://astral.sh/uv/install.ps1 | iex
}

if (-not (Test-Path $VenvPython)) {
    Write-Host "Creating Python 3.11 venv with uv at $VenvDir..."
    uv venv --python 3.11 $VenvDir
}

Write-Host "Installing PyTorch ($CudaIndex)..."
uv pip install --python $VenvPython torch torchaudio --index-url "https://download.pytorch.org/whl/$CudaIndex"

Write-Host "Installing dependencies from requirements.txt..."
uv pip install --python $VenvPython -r $ReqFile

Write-Host "Verifying CUDA GPU..."
& $VenvPython -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

if (-not $SkipTrain) {
    if (-not (Test-Path $MetadataPath)) {
        if (-not (Test-Path $DatasetPath)) {
            Write-Host ""
            Write-Host "No dataset found at $DatasetPath and no $MetadataPath."
            Write-Host "Place your original or authorized .aff/.arcproj + audio folders inside '$DatasetDir/' and re-run."
            exit 0
        }
        Write-Host "Preprocessing $DatasetPath -> $MetadataPath..."
        & $VenvPython (Join-Path $ProjectRoot "workspace\scripts\preprocess_dataset.py") `
            --dataset-root $DatasetPath `
            --out-parquet $MetadataPath
    }

    $MetaFwd = $MetadataPath -replace "\\", "/"
    $DataFwd = $DatasetPath -replace "\\", "/"
    Write-Host "Starting LoRA training ($ConfigName)..."
    Set-Location $OsuT5Dir
    & $VenvPython train.py --config-name $ConfigName `
        "data.train_dataset_path=$MetaFwd" `
        "data.test_dataset_path=$MetaFwd" `
        "data.arcaea_audio_root=$DataFwd"
}
