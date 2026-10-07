$ErrorActionPreference='Continue'
$cred = ("protocol=https`nhost=github.com`n`n" | git credential fill) -split "`n"
$tok = ($cred | Where-Object { $_ -like 'password=*' }) -replace '^password=',''
$list = @(
  @{id=10977886829; name='cold-postcutoff-0.zip'},
  @{id=10978168476; name='cold-postcutoff-2.zip'},
  @{id=10978427913; name='cold-postcutoff-caches.zip'},
  @{id=10977432680; name='full-iron-three.zip'},
  @{id=10978136634; name='full-iron-five.zip'}
)
New-Item -ItemType Directory -Force -Path "D:\AI+钢铁\work\repro\gh" | Out-Null
foreach($x in $list){
  $out = "D:\AI+钢铁\work\repro\gh\" + $x.name
  if ((Test-Path $out) -and ((Get-Item $out).Length -gt 1000)) { Write-Output ("skip " + $x.name); continue }
  $url = "https://api.github.com/repos/3371879035-lang/AI-gt/actions/artifacts/$($x.id)/zip"
  $hdr = & curl.exe -s -D - -o NUL -H "Authorization: Bearer $tok" -H "User-Agent: repro" $url
  $loc = ($hdr | Where-Object { $_ -match '^location:' }) -replace '^location:\s*',''
  & curl.exe -s -L --retry 3 -o $out $loc.Trim()
  Write-Output ("saved {0} {1}" -f $x.name, (Get-Item $out).Length)
}
Write-Output 'ALL-DONE'
