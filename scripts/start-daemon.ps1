param(
    [string]$Model = "",
    [string]$Arch = "",
    [string]$Device = "cuda:0",
    [int]$Port = 8765
)

$RepoRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    Write-Error "Virtual environment not found at $Python. Run 'uv venv .venv' and install dependencies first."
    exit 1
}

$DefaultCkpt = Join-Path $RepoRoot "checkpoints\flowfix-two-tower-roberta"
if (-not $Model) {
    if (Test-Path (Join-Path $DefaultCkpt "two_tower_weights.pt")) {
        $Model = $DefaultCkpt
        $Arch = "two_tower"
    } else {
        $Model = "FacebookAI/roberta-base"
        $Arch = "mlm"
    }
}
if (-not $Arch) { $Arch = "mlm" }

$env:HF_HUB_OFFLINE = "1"
Write-Host "Starting FlowFix daemon on http://127.0.0.1:$Port (model=$Model, arch=$Arch, device=$Device)..."
& $Python (Join-Path $RepoRoot "engine\daemon.py") --model $Model --arch $Arch --device $Device --port $Port
