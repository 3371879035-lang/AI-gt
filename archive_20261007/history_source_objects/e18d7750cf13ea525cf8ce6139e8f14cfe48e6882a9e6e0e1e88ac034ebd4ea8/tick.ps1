# One supervisor tick + OS notification on CHANGE. Scheduled by Windows Task Scheduler.
$now = Get-Date
if ($now -gt (Get-Date "2026-09-30 10:00")) { exit }
$dash = "Z:\DASHBOARD_OVERNIGHT.md"; $inbox = "Z:\INBOX_FOR_ASSISTANT.md"; $stateF = "Z:\research\overnight_rs\tick_state.txt"
$ledgers = @(
  @{n="iron"; f="Z:\research\overnight_rs\iron_ledger.jsonl"},
  @{n="time_kernel"; f="Z:\research\overnight_rs\time_kernel_ledger.jsonl"},
  @{n="dream_abs"; f="Z:\research\dream_loop\ledger_absolute.jsonl"},
  @{n="dream_sq"; f="Z:\research\dream_loop\ledger_squared.jsonl"}
)
$sum = @(); $sig = ""
foreach ($L in $ledgers) {
  if (Test-Path $L.f) {
    $r = Get-Content $L.f | ForEach-Object { try { $_ | ConvertFrom-Json } catch {} }
    $g = @($r | Where-Object { $_.gate }).Count
    $b = $r | Sort-Object sel_mean | Select-Object -First 1
    $sum += ("{0}: {1}条/{2}通过 best={3:N5}" -f $L.n, @($r).Count, $g, [double]$b.sel_mean)
    $sig += ("{0}|{1}|{2};" -f $L.n, @($r).Count, $g)
  } else { $sum += ("{0}: 无ledger" -f $L.n); $sig += "$($L.n)|none;" }
}
foreach ($p in @("iron_line.py","time_kernel_line.py","dream_loop.py")) {
  $a = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like "*$p*" }).Count
  $sum += ("{0}: {1}" -f $p, $(if ($a -gt 0) { "运行中" } else { "已停止" })); $sig += "$p|$a;"
}
$txt = "[" + $now.ToString("HH:mm") + "] " + ($sum -join " | ")
Add-Content -Path $inbox -Value $txt -Encoding UTF8
Add-Content -Path $dash -Value ("`r`n## tick " + $now.ToString("HH:mm:ss") + "`r`n- " + ($sum -join "`r`n- ")) -Encoding UTF8
$prev = if (Test-Path $stateF) { Get-Content $stateF -Raw } else { "" }
if ($prev -and $prev -ne $sig) {
  try { Add-Type -AssemblyName PresentationFramework; [System.Windows.MessageBox]::Show(("状态变化：" + ($sum -join "`n") + "`n`n把这句话发给我（或说‘看结果’）即可继续。"), "高炉夜跑 - 需要你一句回复") } catch {}
}
$sig | Set-Content -Path $stateF -Encoding UTF8
if ((Test-Path $stateF) -and (-not $prev)) { exit }
