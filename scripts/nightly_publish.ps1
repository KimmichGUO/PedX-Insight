# Publish immutable configured revisions, with manifest validation and atomic activation.
# Only the exit code of a child decides success. Text on stderr is copied to the log.
$ErrorActionPreference = 'Stop'
$ExitNothingToPublish = 3   # scripts/build_release.py
$KeepFailedStaging = 2
$Utf8 = New-Object System.Text.UTF8Encoding($false)
$Log = Join-Path $PSScriptRoot 'nightly_publish.log'

function Log($Message) { [IO.File]::AppendAllText($Log, "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $Message`r`n", $Utf8) }
function Invoke-Logged([string]$Exe, [string[]]$Arguments) {
    $ErrorActionPreference = 'Continue'   # function scope only
    & $Exe @Arguments 2>&1 | ForEach-Object {
        $Line = if ($_ -is [System.Management.Automation.ErrorRecord]) { [string]$_.TargetObject } else { [string]$_ }
        [IO.File]::AppendAllText($Log, "$Line`r`n", $Utf8)
    }
}
function Resolve-Commit($Repository, $Reference) {
    $ErrorActionPreference = 'Continue'
    $Output = & git -C $Repository rev-parse --verify --quiet "$($Reference)^{commit}" 2>$null
    if ($LASTEXITCODE -ne 0 -or "$Output".Trim() -notmatch '^[a-f0-9]{40}$') {
        throw "Invalid publication reference '$Reference' in $Repository"
    }
    return "$Output".Trim()
}
function Snapshot($Repository, $Commit, $Destination, $Archive, [string[]]$Paths) {
    New-Item -ItemType Directory -Path $Destination -Force | Out-Null
    Invoke-Logged 'git' (@('-C', $Repository, 'archive', '--format=tar', "--output=$Archive", $Commit) + $Paths)
    if ($LASTEXITCODE -ne 0) { throw "Cannot archive $Repository" }
    # Windows tar. A tar from Git on PATH reads "C:" as a remote host.
    Invoke-Logged (Join-Path $env:SystemRoot 'System32\tar.exe') @('-xf', $Archive, '-C', $Destination)
    if ($LASTEXITCODE -ne 0) { throw "Cannot extract $Repository" }
}
function Remove-OldStaging($Root, [int]$Keep) {
    Get-ChildItem -LiteralPath $Root -Directory -Filter 'pedx_publish_*' |
        Where-Object { $_.Name -match '^pedx_publish_[0-9a-f]{32}$' -and -not ($_.Attributes -band [IO.FileAttributes]::ReparsePoint) } |
        Sort-Object CreationTimeUtc -Descending | Select-Object -Skip $Keep |
        ForEach-Object { Remove-Item -LiteralPath $_.FullName -Recurse -Force -ErrorAction Continue }
}

$SavedEnvironment = @{}
foreach ($Name in @('PEDX_RESULTS_ROOT', 'PEDX_SUMMARY_ROOT', 'PEDX_IMMUTABLE_SOURCE_REVISION', 'PEDX_ENV_FILE', 'NODE_PATH', 'PYTHONUTF8')) {
    $SavedEnvironment[$Name] = [Environment]::GetEnvironmentVariable($Name, 'Process')
}
$TempRoot = $null; $Work = $null; $Release = $null
$Outcome = 'failed'; $ExitCode = 1
try {
    Log 'nightly publish start'
    $env:PYTHONUTF8 = '1'                                  # children write UTF-8 when redirected
    try { [Console]::OutputEncoding = $Utf8 } catch { }    # and PowerShell reads it as UTF-8

    $TempRoot = [IO.Path]::GetFullPath([IO.Path]::GetTempPath())
    $Id = [guid]::NewGuid().ToString('N')
    $Work = Join-Path $TempRoot "pedx_publish_$Id"
    $ReleaseRoot = if ($env:PEDX_RELEASES_ROOT) { $env:PEDX_RELEASES_ROOT } else { Join-Path $env:LOCALAPPDATA 'PedX\releases' }
    $Release = Join-Path $ReleaseRoot ([guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $Work -Force | Out-Null

    $Insight = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
    $Viz = if ($env:PEDX_VISUALIZER_ROOT) { $env:PEDX_VISUALIZER_ROOT } else { Join-Path (Split-Path $Insight -Parent) 'PedX-Visualizer' }
    $Python = if ($env:PEDX_PYTHON) { $env:PEDX_PYTHON } else { Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe' }
    if (-not $env:PEDX_PYTHON -and -not (Test-Path -LiteralPath $Python)) { $Python = (Get-Command python -ErrorAction Stop).Source }
    $Node = if ($env:PEDX_NODE) { $env:PEDX_NODE } else { (Get-Command node -ErrorAction Stop).Source }
    foreach ($Tool in @($Python, $Node)) {
        if (-not (Test-Path -LiteralPath $Tool -PathType Leaf)) { throw "Interpreter not found: $Tool" }
    }
    $ReleaseRef = if ($env:PEDX_PUBLISH_REF) { $env:PEDX_PUBLISH_REF } else { 'refs/heads/main' }
    $VizRef = if ($env:PEDX_VISUALIZER_PUBLISH_REF) { $env:PEDX_VISUALIZER_PUBLISH_REF } else { 'refs/heads/main' }

    $Commit = Resolve-Commit $Insight $ReleaseRef
    $VizCommit = Resolve-Commit $Viz $VizRef
    $InsightSnapshot = Join-Path $Work 'Insight'
    $VizSnapshot = Join-Path $Work 'Visualizer'
    # A release build reads no model weights.
    Snapshot $Insight $Commit $InsightSnapshot (Join-Path $Work 'insight.tar') @('--', '.', ':(exclude)*.pt', ':(exclude)*.pth', ':(exclude)*.onnx')
    Snapshot $Viz $VizCommit $VizSnapshot (Join-Path $Work 'visualizer.tar') @()
    if (-not (Test-Path -LiteralPath (Join-Path $InsightSnapshot 'scripts\build_release.py'))) { throw 'Configured Insight revision has no validated release builder' }
    if (-not (Test-Path -LiteralPath (Join-Path $VizSnapshot 'scripts\publish-release.js'))) { throw 'Configured Visualizer revision has no atomic publisher' }

    $env:PEDX_RESULTS_ROOT = Join-Path $Insight 'analysis_results'
    $env:PEDX_SUMMARY_ROOT = $Release
    $env:PEDX_IMMUTABLE_SOURCE_REVISION = $Commit
    $env:PEDX_ENV_FILE = if ($SavedEnvironment['PEDX_ENV_FILE']) { $SavedEnvironment['PEDX_ENV_FILE'] } elseif (Test-Path -LiteralPath (Join-Path $Viz '.env.local')) { Join-Path $Viz '.env.local' } else { Join-Path $Viz '.env' }
    $env:NODE_PATH = Join-Path $Viz 'node_modules'

    Push-Location $InsightSnapshot
    try {
        Invoke-Logged $Python @('-B', '-m', 'scripts.build_release', '--output', $Release, '--results-root', $env:PEDX_RESULTS_ROOT, '--mapping', (Join-Path $Insight 'mapping.csv'))
        $BuildCode = $LASTEXITCODE
    } finally { Pop-Location }
    if ($BuildCode -eq $ExitNothingToPublish) {
        $Outcome = 'nothing'
        Log 'SKIP: nothing to publish yet; previous active release retained'
    } elseif ($BuildCode -ne 0) {
        throw "Release preparation failed (exit $BuildCode); previous active release retained"
    } else {
        Push-Location $VizSnapshot
        try {
            Invoke-Logged $Node @('scripts/publish-release.js', '--csv-dir', $Release)
            if ($LASTEXITCODE -ne 0) { throw "Atomic publication failed (exit $LASTEXITCODE); previous active release retained" }
        } finally { Pop-Location }
        $Outcome = 'published'
        Log "published Insight=$Commit Visualizer=$VizCommit release=$Release"
    }
    $ExitCode = 0
} catch {
    Log "FAIL: $($_.Exception.Message); staging retained at $Work"
} finally {
    foreach ($Name in $SavedEnvironment.Keys) { [Environment]::SetEnvironmentVariable($Name, $SavedEnvironment[$Name], 'Process') }
    # Cleanup touches only the two folders named above and old staging folders of this script.
    if ($Work -and $Outcome -ne 'failed') { Remove-Item -LiteralPath $Work -Recurse -Force -ErrorAction Continue }
    if ($Release -and (Test-Path -LiteralPath $Release) -and -not (Test-Path -LiteralPath (Join-Path $Release 'release_manifest.json'))) {
        Remove-Item -LiteralPath $Release -Recurse -Force -ErrorAction Continue
    }
    if ($TempRoot) { Remove-OldStaging $TempRoot $KeepFailedStaging }
}
exit $ExitCode
