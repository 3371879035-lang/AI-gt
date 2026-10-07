$ErrorActionPreference = 'Stop'
$taskBase = $PSScriptRoot
$taskPlan = Get-Content -LiteralPath (Join-Path $taskBase 'CLEANUP_PLAN.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$taskRemote = Get-Content -LiteralPath (Join-Path $taskBase 'REMOTE_BACKUP_VERIFIED.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if (-not $taskPlan.backup_and_source_push_verified -or -not $taskRemote.all_remote_sha256_verified) { throw 'Backup proof missing' }
$taskAllowedRoots = @('D:\AI+钢铁','D:\AI+钢铁1','D:\AI+钢铁2','D:\AI+钢铁3','D:\AI+钢铁4','D:\AI+钢铁5')
$taskResults = [System.Collections.Generic.List[object]]::new()
$taskBefore = (Get-PSDrive -Name D).Free
foreach ($taskTarget in $taskPlan.targets) {
    $taskRoot = [System.IO.Path]::GetFullPath([string]$taskTarget.root).TrimEnd('\')
    $taskPath = [System.IO.Path]::GetFullPath([string]$taskTarget.path)
    if ($taskAllowedRoots -notcontains $taskRoot) { throw "Unexpected root: $taskRoot" }
    if (-not $taskPath.StartsWith($taskRoot + '\',[StringComparison]::OrdinalIgnoreCase)) { throw "Removal outside workspace: $taskPath" }
    foreach ($taskKeep in $taskPlan.preserved_paths) {
        $taskKeepPath = [System.IO.Path]::GetFullPath([string]$taskKeep).TrimEnd('\')
        if ($taskPath.Equals($taskKeepPath,[StringComparison]::OrdinalIgnoreCase) -or $taskPath.StartsWith($taskKeepPath+'\',[StringComparison]::OrdinalIgnoreCase) -or $taskKeepPath.StartsWith($taskPath+'\',[StringComparison]::OrdinalIgnoreCase)) { throw "Removal intersects preserved path: $taskPath" }
    }
    if (Test-Path -LiteralPath $taskPath) {
        $taskResolved = (Resolve-Path -LiteralPath $taskPath).Path
        if (-not $taskResolved.StartsWith($taskRoot+'\',[StringComparison]::OrdinalIgnoreCase)) { throw "Resolved removal outside workspace: $taskResolved" }
        $taskItem = Get-Item -LiteralPath $taskPath -Force
        if (($taskItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) { throw "Removal target is a reparse point: $taskPath" }
        try {
            Remove-Item -LiteralPath $taskResolved -Recurse -Force -ErrorAction Stop
            $taskResults.Add([pscustomobject]@{path=$taskPath;deleted=$true;bytes=[long]$taskTarget.bytes;files=[long]$taskTarget.files})
        } catch {
            $taskResults.Add([pscustomobject]@{path=$taskPath;deleted=$false;bytes=0;error=$_.Exception.Message})
        }
    }
}
$taskAfter = (Get-PSDrive -Name D).Free
$taskReceipt = [pscustomobject]@{completed_at=(Get-Date -Format o);disk_free_before=$taskBefore;disk_free_after=$taskAfter;disk_free_increase=($taskAfter-$taskBefore);results=$taskResults;backup_release=$taskRemote.release_url}
$taskReceipt | ConvertTo-Json -Depth 7 | Set-Content -LiteralPath (Join-Path $taskBase 'CLEANUP_EXECUTION.json') -Encoding UTF8
Write-Output ('CLEANUP_COMPLETE freed_GiB=' + [Math]::Round(($taskAfter-$taskBefore)/1GB,3))
