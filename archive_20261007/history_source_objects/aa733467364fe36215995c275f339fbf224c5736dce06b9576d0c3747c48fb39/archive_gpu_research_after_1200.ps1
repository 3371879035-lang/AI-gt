param([switch]$AllowExisting)
$ErrorActionPreference = 'Stop'
$deadline = [DateTimeOffset]::Parse('2026-10-04T12:00:00+08:00')
if ([DateTimeOffset]::Now -lt $deadline) { throw 'Copy is gated until 2026-10-04 12:00 BJT.' }
$remoteRoot = '/home/ubuntu/ai_gt_gpu_20261003'
$remoteAccount = 'ubuntu@117.50.220.91'
$destinationParent = 'D:\AI+钢铁4'
$destination = Join-Path $destinationParent 'ai_gt_gpu_20261003'
$verification = Join-Path $destinationParent ('archive_verification_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
$sshOptions = @('-o','BatchMode=yes','-o','ConnectTimeout=15','-o','IdentitiesOnly=yes','-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile=C:/Users/huani/.ssh/known_hosts_ai_gt_ucloud_20261003','-i','C:/Users/huani/.ssh/id_ed25519_ai_gt_ucloud_20261003')
$required = @('noise_weighted_e235_v1/AUDIT.json','noise_weighted_e235_v1/RESULT.json','gami_pair_v2/P_deep/FREEZE.json','gami_pair_v2/P_deep/runs/P/COMPLETED.json','gami_pair_v2/P_deep/runs/P/AUDIT_COMPLETED.json','gami_pair_v2/P_deep/runs/P/step00500.pt','gami_pair_v2/C_deep/FREEZE.json','gami_pair_v2/C_deep/runs/C/COMPLETED.json','gami_pair_v2/C_deep/runs/C/AUDIT_COMPLETED.json','gami_pair_v2/C_deep/runs/C/step00500.pt')
if ((Test-Path -LiteralPath $destination) -and -not $AllowExisting) { throw ('Destination already exists: ' + $destination + '. Use a new directory or -AllowExisting after inspecting it.') }
New-Item -ItemType Directory -Force -Path $destinationParent,$verification | Out-Null
function Invoke-Remote([string]$Command) {
    $result = & ssh.exe @sshOptions $remoteAccount $Command
    if ($LASTEXITCODE -ne 0) { throw ('Remote read command failed with exit ' + $LASTEXITCODE) }
    return $result
}
$preflight = Invoke-Remote "test -d $remoteRoot && find $remoteRoot -type l -printf '%P -> %l\n'"
if ($preflight) { $preflight | Set-Content -Encoding UTF8 (Join-Path $verification 'SYMLINKS.txt'); throw 'Source contains symlinks; inspect before copying to avoid dereferencing outside the root.' }
$active = Invoke-Remote "ps -eo pid=,args= | awk '/python/ && /ai_gt_gpu_20261003/ && !/awk/ {print}'"
if ($active) { $active | Set-Content -Encoding UTF8 (Join-Path $verification 'ACTIVE_PROCESSES.txt'); throw 'Research Python process is still active. This runner does not stop processes; obtain a stable source snapshot first.' }
$metadata = @(Invoke-Remote "find $remoteRoot -type f -printf '%P\t%s\t%T@\n' | sort")
$metadata | Set-Content -Encoding UTF8 (Join-Path $verification 'REMOTE_FILE_METADATA.tsv')
$hashes = @(Invoke-Remote "cd $remoteRoot && find . -type f -print0 | sort -z | xargs -0 sha256sum")
$hashes | Set-Content -Encoding UTF8 (Join-Path $verification 'REMOTE_SHA256SUMS.txt')
$hashByPath = @{}
foreach ($line in $hashes) {
    if ($line -notmatch '^([a-f0-9]{64})  \./(.+)$') { throw ('Unexpected hash record: ' + $line) }
    $hashByPath[$Matches[2]] = $Matches[1]
}
foreach ($relative in $required) { if (-not $hashByPath.ContainsKey($relative)) { throw ('Missing required source: ' + $relative) } }
$copyStart = [DateTimeOffset]::Now.ToString('o')
& scp.exe @sshOptions -r -p "${remoteAccount}:${remoteRoot}" $destinationParent
if ($LASTEXITCODE -ne 0) { throw ('scp failed with exit ' + $LASTEXITCODE + '; preserve partial files and rerun after inspection.') }
$mismatches = @()
$verified = 0
foreach ($relative in $hashByPath.Keys) {
    $localPath = Join-Path $destination $relative.Replace('/',[IO.Path]::DirectorySeparatorChar)
    if (-not (Test-Path -LiteralPath $localPath -PathType Leaf)) { $mismatches += [pscustomobject]@{path=$relative;reason='missing'}; continue }
    $actual = (Get-FileHash -LiteralPath $localPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $hashByPath[$relative]) { $mismatches += [pscustomobject]@{path=$relative;reason='sha256_mismatch';expected=$hashByPath[$relative];actual=$actual} } else { $verified++ }
}
$metadataAfter = @(Invoke-Remote "find $remoteRoot -type f -printf '%P\t%s\t%T@\n' | sort")
$metadataAfter | Set-Content -Encoding UTF8 (Join-Path $verification 'REMOTE_FILE_METADATA_AFTER.tsv')
$changed = @(Compare-Object $metadata $metadataAfter)
$changed | ConvertTo-Json -Depth 5 | Set-Content -Encoding UTF8 (Join-Path $verification 'SOURCE_METADATA_CHANGED.json')
$result = [ordered]@{schema='remote_gpu_full_copy_verification_v1';source=$remoteAccount+':'+$remoteRoot;destination=$destination;copy_start=$copyStart;finished=[DateTimeOffset]::Now.ToString('o');expected_files=$hashByPath.Count;verified_files=$verified;hash_mismatches=$mismatches.Count;source_metadata_changed=$changed.Count;required_artifacts=$required;pass=($mismatches.Count -eq 0 -and $changed.Count -eq 0);scientific_reaudit=$false;no_processes_stopped=$true;remote_data_deleted=$false;mismatches=$mismatches}
$result | ConvertTo-Json -Depth 8 | Set-Content -Encoding UTF8 (Join-Path $verification 'ARCHIVE_COPY_RESULT.json')
if (-not $result.pass) { throw ('Archive verification failed. Inspect ' + $verification) }
Write-Output ('ARCHIVE_COPY_VERIFIED: ' + $destination)
Write-Output ('Verification: ' + $verification)
