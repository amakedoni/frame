param(
    [string]$Executable = 'label-studio',
    [ValidateRange(1,65535)][int]$Port = 8091
)

$ErrorActionPreference = 'Stop'
$package = (Resolve-Path -LiteralPath $PSScriptRoot).Path
if (-not (Test-Path -LiteralPath (Join-Path $package 'manifest.json'))) {
    throw 'Распакуйте архив полностью и запускайте скрипт из папки с manifest.json.'
}
$env:LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED = 'true'
$env:LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT = $package
$env:LABEL_STUDIO_BASE_DATA_DIR = Join-Path $package 'studio'
$env:LABEL_STUDIO_COLLECT_ANALYTICS = 'false'
& $Executable start --data-dir $env:LABEL_STUDIO_BASE_DATA_DIR --internal-host 127.0.0.1 --port $Port --no-browser
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
