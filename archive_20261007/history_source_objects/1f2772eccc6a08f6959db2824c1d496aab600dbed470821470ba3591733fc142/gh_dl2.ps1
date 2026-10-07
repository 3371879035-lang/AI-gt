param([long]$Id, [string]$Out)
$ProgressPreference='SilentlyContinue'
$cred = ("protocol=https`nhost=github.com`n`n" | git credential fill) -split "`n"
$tok = ($cred | Where-Object { $_ -like 'password=*' }) -replace '^password=',''
$url = "https://api.github.com/repos/3371879035-lang/AI-gt/actions/artifacts/$Id/zip"
$hdr = & curl.exe -s -D - -o NUL -H "Authorization: Bearer $tok" -H "User-Agent: repro" $url
$loc = ($hdr | Where-Object { $_ -match '^location:' }) -replace '^location:\s*',''
if (-not $loc) { Write-Output 'NO-LOCATION'; Write-Output ($hdr | Select-Object -First 5); exit 1 }
& curl.exe -s -L --retry 3 -o $Out $loc.Trim()
Write-Output ("saved {0} bytes={1}" -f $Out, (Get-Item $Out).Length)
