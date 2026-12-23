param(
    [string]$CaptureDirectory,
    [double]$BaselineM,
    [int]$ReferenceIndex = 1,
    [int]$CurrentIndex = 2,
    [switch]$Check
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$python = Join-Path $projectRoot '.venv/Scripts/python.exe'
$runner = Join-Path $PSScriptRoot 'run_motion_stereo.py'
if (-not (Test-Path -LiteralPath $python)) { throw 'Project .venv is missing.' }
if ($Check) {
    & $python $runner --check
} else {
    if ([string]::IsNullOrWhiteSpace($CaptureDirectory) -or $BaselineM -le 0 -or
        [double]::IsNaN($BaselineM) -or [double]::IsInfinity($BaselineM)) {
        throw 'Provide -CaptureDirectory and the ruler-measured -BaselineM in meters.'
    }
    $baselineArgument = $BaselineM.ToString([Globalization.CultureInfo]::InvariantCulture)
    & $python $runner --capture $CaptureDirectory --baseline-m $baselineArgument `
        --reference-index $ReferenceIndex --current-index $CurrentIndex
}
exit $LASTEXITCODE
