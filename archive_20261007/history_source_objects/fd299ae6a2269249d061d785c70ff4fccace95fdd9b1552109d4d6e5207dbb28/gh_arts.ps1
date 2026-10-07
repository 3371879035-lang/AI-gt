$cred = ("protocol=https`nhost=github.com`n`n" | git credential fill) -split "`n"
$tok = ($cred | Where-Object { $_ -like 'password=*' }) -replace '^password=',''
$H=@{Authorization="Bearer $tok";'User-Agent'='repro';Accept='application/vnd.github+json'}
$a = Invoke-RestMethod "https://api.github.com/repos/3371879035-lang/AI-gt/actions/artifacts?per_page=60" -Headers $H
Write-Output ("total={0}" -f $a.total_count)
foreach($x in $a.artifacts){ Write-Output ("{0} | {1} | {2:N0} B | {3} | expired={4}" -f $x.id, $x.name, $x.size_in_bytes, $x.created_at, $x.expired) }
