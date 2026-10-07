param(
  [Parameter(Mandatory=$true)][string]$Archive,
  [Parameter(Mandatory=$true)][string]$AdmissionJson,
  [Parameter(Mandatory=$true)][string]$StaticAuditJson,
  [Parameter(Mandatory=$true)][string]$ExpectedSha256,
  [Parameter(Mandatory=$true)][string]$RemoteRoot,
  [string]$RemoteHost = 'connect.nmb1.seetacloud.com',
  [int]$Port = 13945
)
$ErrorActionPreference = 'Stop'
if (!(Test-Path -LiteralPath $Archive -PathType Leaf)) { throw "archive missing: $Archive" }
if (!(Test-Path -LiteralPath $AdmissionJson -PathType Leaf)) { throw "admission missing: $AdmissionJson" }
if (!(Test-Path -LiteralPath $StaticAuditJson -PathType Leaf)) { throw "static audit missing: $StaticAuditJson" }
$ad = Get-Content -LiteralPath $AdmissionJson -Raw -Encoding UTF8 | ConvertFrom-Json
$st = Get-Content -LiteralPath $StaticAuditJson -Raw -Encoding UTF8 | ConvertFrom-Json
if ($ad.status -notin @('ADMITTED_FOR_CLOUD_RUN','ADMITTED_FOR_REAL_RUN')) { throw "admission is not cloud-approved: $($ad.status)" }
if ($st.status -ne 'PASS') { throw "static audit is not PASS: $($st.status); dry-only source is refused" }
if ($ad.query_labels_loaded -eq $true -or $ad.outer_labels_uploaded -eq $true) { throw 'label/outer truth flag is present; refuse upload' }
$got = (Get-FileHash -LiteralPath $Archive -Algorithm SHA256).Hash.ToLowerInvariant()
if ($got -ne $ExpectedSha256.ToLowerInvariant()) { throw "archive SHA256 mismatch: got $got expected $ExpectedSha256" }
Write-Host "GUARD PASS: $got; admission=$($ad.status); static=$($st.status); remote=$RemoteHost`:$Port$RemoteRoot"
$base = Split-Path -Leaf $Archive
$remote = "root@$RemoteHost`:$RemoteRoot/$base"
& scp -o StrictHostKeyChecking=accept-new -o PreferredAuthentications=password,keyboard-interactive -o PubkeyAuthentication=no -P $Port -- $Archive $remote
if ($LASTEXITCODE -ne 0) { throw "scp failed with exit $LASTEXITCODE" }
Write-Host "UPLOAD COMPLETE: $remote"
