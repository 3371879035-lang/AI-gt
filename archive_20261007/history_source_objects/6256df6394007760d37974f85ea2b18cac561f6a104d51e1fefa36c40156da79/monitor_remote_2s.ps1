param(
  [Parameter(Mandatory=$true)][int]$Pid,
  [Parameter(Mandatory=$true)][string]$RemoteHost,
  [int]$Port = 13945,
  [int]$Count = 30,
  [string]$OutFile = 'gpu_monitor_2s.csv'
)
$ErrorActionPreference = 'Stop'
if ($Count -lt 1) { throw 'Count must be positive' }
$remote = "for i in `$(seq 1 $Count); do date -u +%Y-%m-%dT%H:%M:%SZ; ps -p $Pid -o pid=,lstart=,etime=,cmd= || true; nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits; sleep 2; done"
& ssh -o StrictHostKeyChecking=accept-new -o PreferredAuthentications=password,keyboard-interactive -o PubkeyAuthentication=no -p $Port "root@$RemoteHost" $remote | Tee-Object -FilePath $OutFile
