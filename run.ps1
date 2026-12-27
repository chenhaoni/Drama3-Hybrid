$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    # -E and -s isolate Python without altering the caller's activated environment.
    & .\.venv\Scripts\python.exe -E -s -B -X utf8 -u -m @args
    $result = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $result
