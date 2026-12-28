param(
    [ValidateSet("", "small", "medium", "large")]
    [string]$Tier = "",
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

$ArgsList = @((Join-Path $RepoRoot "engine\daemon.py"), "--device", $Device, "--port", "$Port")
if ($Tier) { $ArgsList += @("--tier", $Tier) }
if ($Model) { $ArgsList += @("--model", $Model) }
if ($Arch) { $ArgsList += @("--arch", $Arch) }

$TierLabel = if ($Tier) { $Tier } else { "saved/medium (default)" }
Write-Host "Starting FlowFix daemon on http://127.0.0.1:$Port (tier=$TierLabel, device=$Device)..."
& $Python @ArgsList
