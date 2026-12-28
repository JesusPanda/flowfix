param(
    [ValidateSet("small", "medium", "large")]
    [string]$Tier = "large",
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

$env:HF_HUB_OFFLINE = "1"
$ArgsList = @((Join-Path $RepoRoot "engine\daemon.py"), "--tier", $Tier, "--device", $Device, "--port", "$Port")
if ($Model) { $ArgsList += @("--model", $Model) }
if ($Arch) { $ArgsList += @("--arch", $Arch) }

Write-Host "Starting FlowFix daemon on http://127.0.0.1:$Port (tier=$Tier, device=$Device)..."
& $Python @ArgsList
