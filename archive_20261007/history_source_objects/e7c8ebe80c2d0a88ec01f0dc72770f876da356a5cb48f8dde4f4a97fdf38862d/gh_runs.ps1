$cred = ("protocol=https`nhost=github.com`n`n" | git credential fill) -split "`n"
$tok = ($cred | Where-Object { $_ -like 'password=*' }) -replace '^password=',''
$H=@{Authorization="Bearer $tok";'User-Agent'='repro';Accept='application/vnd.github+json'}
foreach($rid in 36437339135,36438571918){
  $j = Invoke-RestMethod "https://api.github.com/repos/3371879035-lang/AI-gt/actions/runs/$rid/jobs?per_page=20" -Headers $H
  Write-Output ("=== run {0}: jobs={1}" -f $rid, $j.total_count)
  foreach($x in $j.jobs){ Write-Output ("    {0,-42} {1,-12} {2}" -f $x.name, $x.status, $x.conclusion) }
}
