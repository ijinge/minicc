# Fix PATH Environment Variable Script
# Run with: powershell -ExecutionPolicy Bypass -File fix_path.ps1

$ErrorActionPreference = "SilentlyContinue"

# Get current user PATH
$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
$paths = $userPath -split ';' | Where-Object { $_ -ne '' }

$validPaths = @()
$removedPaths = @()

foreach ($p in $paths) {
    # Skip if empty
    if ([string]::IsNullOrWhiteSpace($p)) { continue }

    # Check if path exists (directory or file)
    $expanded = [System.Environment]::ExpandEnvironmentVariables($p)
    if (Test-Path $expanded -PathType Any) {
        $validPaths += $p
    } else {
        $removedPaths += $p
    }
}

# Ensure node_global is in PATH
$nodeGlobal = "C:\Environment\node\node_global"
if ($nodeGlobal -notin $validPaths) {
    $validPaths = @($nodeGlobal) + $validPaths
    Write-Host "[ADDED] $nodeGlobal" -ForegroundColor Green
}

# Show removed paths
if ($removedPaths.Count -gt 0) {
    Write-Host "`n[REMOVED] Invalid paths:" -ForegroundColor Yellow
    foreach ($p in $removedPaths) {
        Write-Host "  - $p" -ForegroundColor DarkYellow
    }
}

# Build new PATH
$newPath = $validPaths -join ';'

# Save to user environment
[Environment]::SetEnvironmentVariable("Path", $newPath, "User")

Write-Host "`n[SUCCESS] PATH has been fixed!" -ForegroundColor Green
Write-Host "New PATH has $($validPaths.Count) entries." -ForegroundColor Cyan

# Update current session PATH
$env:Path = $newPath

# Verify claude is accessible
Write-Host "`n[TEST] Testing claude command..."
try {
    & "$nodeGlobal\claude" --version
    Write-Host "`n[OK] Claude Code is now accessible!" -ForegroundColor Green
} catch {
    Write-Host "[ERROR] Failed to run claude" -ForegroundColor Red
}

Write-Host "`nPlease restart your terminal for changes to take full effect." -ForegroundColor Cyan
