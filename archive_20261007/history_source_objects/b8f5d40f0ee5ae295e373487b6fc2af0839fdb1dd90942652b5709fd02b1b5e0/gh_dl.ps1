param([long]$Id, [string]$Out)
$cred = ("protocol=https`nhost=github.com`n`n" | git credential fill) -split "`n"
$tok = ($cred | Where-Object { $_ -like 'password=*' }) -replace '^password=',''
$H = @{ Authorization = "Bearer $tok"; 'User-Agent'='repro'; Accept='application/vnd.github+json' }
$url = "https://api.github.com/repos/3371879035-lang/AI-gt/actions/artifacts/$Id/zip"
$loc = $null
try { $r = Invoke-WebRequest $url -Headers $H -MaximumRedirection 0 -ErrorAction Stop; $loc = $r.Headers.Location }
catch { if ($_.Exception.Response.Headers.Location) { $loc = $_.Exception.Response.Headers.Location.ToString() } else { $loc = $_.Exception.Response.ResponseUri.ToString() } }
if (-not $loc) { Write-Output 'NO-LOCATION'; exit 1 }
$loc = $loc.ToString()
Write-Output ("signed-url-host={0}" -f ([uri]$loc).Host)
Invoke-WebRequest $loc -OutFile $Out -TimeoutSec 900
Write-Output ("saved {0} bytes={1}" -f $Out, (Get-Item $Out).Length)

