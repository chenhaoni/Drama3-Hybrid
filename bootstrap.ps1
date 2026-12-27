[CmdletBinding()]
param(
    [string]$Checkpoint,
    [switch]$SkipCache
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$root = $PSScriptRoot
if ($env:OS -ne 'Windows_NT' -or -not [Environment]::Is64BitOperatingSystem) {
    throw 'Windows x64 is required.'
}
$uv = (Get-Command uv -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
Get-Command git -CommandType Application -ErrorAction Stop | Out-Null
if ($Checkpoint) {
    $Checkpoint = (Get-Item -LiteralPath $Checkpoint -ErrorAction Stop).FullName
}
function Invoke-CheckedProgram {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program exited with code $LASTEXITCODE." }
}
Push-Location -LiteralPath $root
try {
    $runtime = Join-Path $root '.venv\Scripts\python.exe'
    $stamp = Join-Path $root '.local\drama3-public-setup-v1'
    if ((Test-Path -LiteralPath '.venv') -and -not (Test-Path -LiteralPath $stamp)) {
        throw 'An existing environment belongs to a different setup. Use a fresh checkout.'
    }
    if ((Test-Path -LiteralPath '.local\baseline.json') -and -not (Test-Path -LiteralPath $stamp)) {
        throw 'Existing local snapshot detected. Use a fresh checkout.'
    }
    if (-not (Test-Path -LiteralPath $stamp)) {
        New-Item -ItemType Directory -Force -Path '.local' | Out-Null
        New-Item -ItemType File -Path $stamp | Out-Null
    }
    New-Item -ItemType Directory -Force -Path 'runs' | Out-Null
    if (-not (Test-Path -LiteralPath $runtime)) {
        Invoke-CheckedProgram $uv @('venv','--python','3.12','.venv')
    }
    $flags = @('-I','-B','-X','utf8','-u')
    Invoke-CheckedProgram $runtime ($flags + @('-c','import sys,struct; assert sys.version_info[:2]==(3,12) and struct.calcsize(''P'')==8'))
    Write-Host 'Installing Windows CUDA dependencies inside .venv'
    # Resolve PyPI packages and both hash-pinned CUDA wheels together.
    Invoke-CheckedProgram $uv @('pip','install','--python',$runtime,'--override','tools\overrides.txt','-r','requirements.txt')
    $setupArgs = $flags + @('tools\setup_runtime.py')
    if ($Checkpoint) { $setupArgs += @('--checkpoint',$Checkpoint) }
    Invoke-CheckedProgram $runtime $setupArgs
    Write-Host 'Checking the installed Python dependencies and plan without loading the model'
    Invoke-CheckedProgram $runtime @('-E','-s','-B','-X','utf8','-u','-m','study.engine_v2','plan','--free-vram','12','--available-ram','24','--commit-headroom','26')
    if (-not $SkipCache) {
        Write-Host 'Preparing and verifying the expert bank and W8 cache. Allow several minutes.'
        Invoke-CheckedProgram $runtime @('-E','-s','-B','-X','utf8','-u','-m','study.engine_v2','prepare','runs/cache')
        Write-Host 'Ready. Double-click Start-Studio.cmd to open the local workbench.'
    } else {
        Write-Host 'Cache step skipped. Before generation, run: .\run.ps1 study.engine_v2 prepare runs/cache'
    }
} finally {
    Pop-Location
}
