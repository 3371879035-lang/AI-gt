$ErrorActionPreference='Stop'
$cred = ("protocol=https`nhost=github.com`n`n" | git credential fill) -split "`n"
$tok = ($cred | Where-Object { $_ -like 'password=*' }) -replace '^password=',''
if (-not $tok) { Write-Output 'NO-TOKEN'; exit 1 }
$H = @{ Authorization = "Bearer $tok"; 'User-Agent'='repro-probe'; Accept='application/vnd.github+json' }
$repo = Invoke-RestMethod "https://api.github.com/repos/3371879035-lang/AI-gt" -Headers $H
Write-Output ("repo={0} private={1} default={2}" -f $repo.full_name, $repo.private, $repo.default_branch)
$runs = Invoke-RestMethod "https://api.github.com/repos/3371879035-lang/AI-gt/actions/runs?per_page=30" -Headers $H
Write-Output ("workflow_runs_total={0}" -f $runs.total_count)
foreach ($r in $runs.workflow_runs) {
  Write-Output ("  run {0} | {1} | {2} | {3} | {4}" -f $r.id, $r.name, $r.head_branch, $r.status, $r.conclusion)
}
$arts = Invoke-RestMethod "https://api.github.com/repos/3371879035-lang/AI-gt/actions/artifacts?per_page=50" -Headers $H
Write-Output ("artifacts_total={0}" -f $arts.total_count)
foreach ($a in $arts.artifacts) {
  Write-Output ("  art {0} | {1} | size={2} | expired={3} | created={4}" -f $a.id, $a.name, $a.size_in_bytes, $a.expired, $a.created_at)
}
