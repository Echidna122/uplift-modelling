$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
foreach ($module in @('src.prepare','src.train','src.compare','src.report')) {
    & $python -u -m $module
    if ($LASTEXITCODE -ne 0) { throw "$module failed" }
}
