$ErrorActionPreference = 'Stop'
$taskBase = [System.IO.Path]::GetFullPath($PSScriptRoot).TrimEnd('\')
if ($taskBase -ne 'D:\钢铁归档_20261007') { throw 'Unexpected staging directory' }
$taskRemote = Get-Content -LiteralPath (Join-Path $taskBase 'REMOTE_BACKUP_VERIFIED.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$taskRestore = Get-Content -LiteralPath (Join-Path $taskBase 'REMOTE_RESTORE_VERIFIED.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if (-not $taskRemote.all_remote_sha256_verified -or -not $taskRestore.passed) { throw 'Remote recovery proof missing' }
$taskResults = [System.Collections.Generic.List[object]]::new()
$taskBefore = (Get-PSDrive D).Free
foreach ($taskAsset in $taskRemote.assets) {
    if ($taskAsset.name -notmatch '^steel_objects_[0-9]+\.zip$') { continue }
    $taskPath = Join-Path (Join-Path $taskBase 'assets') $taskAsset.name
    if (-not (Test-Path -LiteralPath $taskPath)) { continue }
    $taskItem = Get-Item -LiteralPath $taskPath
    if ($taskItem.Length -ne $taskAsset.bytes -or -not $taskAsset.verified) { throw "Asset mismatch: $taskPath" }
    $taskHash = (Get-FileHash -LiteralPath $taskPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($taskHash -ne $taskAsset.sha256) { throw "Asset changed after upload: $taskPath" }
    Remove-Item -LiteralPath $taskPath -Force
    $taskResults.Add([pscustomobject]@{path=$taskPath;bytes=$taskItem.Length;remote_sha256_verified=$true})
}
$taskSnapshot = Get-Content -LiteralPath (Join-Path $taskBase 'SNAPSHOT_FILES.jsonl') -Encoding UTF8 | Where-Object { $_ -match '"root": "__git_history__"' } | ForEach-Object { $_ | ConvertFrom-Json } | Where-Object { $_.relative -match '^repository_[0-9]+\.bundle$' }
foreach ($taskBundle in $taskSnapshot) {
    $taskPath = Join-Path (Join-Path $taskBase 'git_history') $taskBundle.relative
    if (-not (Test-Path -LiteralPath $taskPath)) { continue }
    $taskItem = Get-Item -LiteralPath $taskPath
    $taskHash = (Get-FileHash -LiteralPath $taskPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($taskItem.Length -ne $taskBundle.bytes -or $taskHash -ne $taskBundle.sha256) { throw "Bundle mismatch: $taskPath" }
    Remove-Item -LiteralPath $taskPath -Force
    $taskResults.Add([pscustomobject]@{path=$taskPath;bytes=$taskItem.Length;remote_snapshot_verified=$true})
}
$taskTemporaryRestore = Join-Path $taskBase 'remote_restore_test'
if (Test-Path -LiteralPath $taskTemporaryRestore) {
    $taskResolved = (Resolve-Path -LiteralPath $taskTemporaryRestore).Path
    if ($taskResolved -ne 'D:\钢铁归档_20261007\remote_restore_test' -or -not $taskResolved.StartsWith($taskBase+'\',[StringComparison]::OrdinalIgnoreCase)) { throw 'Restore test cleanup outside staging' }
    if (((Get-Item -LiteralPath $taskResolved).Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) { throw 'Restore test path is a link' }
    Remove-Item -LiteralPath $taskResolved -Recurse -Force
}
$taskAfter = (Get-PSDrive D).Free
[pscustomobject]@{completed_at=(Get-Date -Format o);disk_free_before=$taskBefore;disk_free_after=$taskAfter;disk_free_increase=($taskAfter-$taskBefore);removed=$taskResults;remote_restore_test_removed=$true} | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $taskBase 'STAGING_CLEANUP_VERIFIED.json') -Encoding UTF8
Write-Output ('STAGING_CLEANUP_COMPLETE freed_GiB=' + [Math]::Round(($taskAfter-$taskBefore)/1GB,3))
