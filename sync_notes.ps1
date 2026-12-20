param(
    [string]$SourceVault = "D:\TakeshiNoVault\2. Literature notes\Reports\Spin1NQS",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$DestNotes = Join-Path $PSScriptRoot "notes"

if ($SourceVault -eq "C:\path\to\YourVault") {
    Write-Error "Please set `$SourceVault in sync_notes.ps1 (or pass -SourceVault `"<path>`")."
    exit 1
}

if (-not (Test-Path -LiteralPath $SourceVault -PathType Container)) {
    Write-Error "Source folder not found: $SourceVault"
    exit 1
}

$argsList = @(
    $SourceVault,
    $DestNotes,
    "/MIR",
    "/XD", ".obsidian", ".git", ".trash",
    "/NFL", "/NDL"
)

if ($DryRun) {
    $argsList += "/L"
    Write-Host "[DryRun] Checking diff: $SourceVault -> $DestNotes"
} else {
    Write-Host "Syncing: $SourceVault -> $DestNotes"
}

& robocopy @argsList
$code = $LASTEXITCODE

# robocopy exit codes 0-7 indicate success (with or without changes)
if ($code -ge 8) {
    Write-Error "robocopy failed with exit code $code."
    exit $code
}

Write-Host "Done (robocopy exit code: $code)."
exit 0
