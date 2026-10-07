# Switcher: every 30 min, if a running family has 0 gate passes after >=45 min, kill it and start the next
# pre-registered family. Writes decisions to the dashboard and to Z:\INBOX_FOR_ASSISTANT.md.
$dash = "Z:\DASHBOARD_OVERNIGHT.md"; $inbox = "Z:\INBOX_FOR_ASSISTANT.md"
$fam = @(
  @{ name="dream_abs"; ledger="Z:\research\dream_loop\ledger_absolute.jsonl"; match="absolute_error" },
  @{ name="dream_sq";  ledger="Z:\research\dream_loop\ledger_squared.jsonl";  match="squared_error" }
)
$next = @("Z:\driver\time_kernel_line.py")
$switched = $false
while ((Get-Date) -lt (Get-Date "2026-09-30 09:30")) {
  $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"; $block = @("", "## switcher $ts")
  foreach ($f in $fam) {
    if (Test-Path $f.ledger) {
      $recs = Get-Content $f.ledger | ForEach-Object { try { $_ | ConvertFrom-Json } catch {} }
      $g = @($recs | Where-Object { $_.gate }).Count
      $age = ((Get-Date) - (Get-Item $f.ledger).CreationTime).TotalMinutes
      $block += ("- {0}: {1} evaluated, {2} gate passes, ledger age {3:N0} min" -f $f.name, @($recs).Count, $g, $age)
      if ((-not $switched) -and $g -eq 0 -and $age -ge 45) {
        Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like ("*" + $f.match + "*") } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
        $block += ("- SWITCH: {0} had 0 gate passes after {1:N0} min -> stopped" -f $f.name, $age)
      }
    }
  }
  if ((-not $switched) -and (Test-Path "Z:\research\dream_loop\ledger_absolute.jsonl") -and (Test-Path "Z:\research\dream_loop\ledger_squared.jsonl")) {
    $allsq = Get-Content "Z:\research\dream_loop\ledger_squared.jsonl" | ForEach-Object { try { $_ | ConvertFrom-Json } catch {} }
    $alive = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like "*dream_loop.py*" }).Count
    if ($alive -eq 0 -and @($allsq | Where-Object { $_.gate }).Count -eq 0) {
      Start-Process -FilePath python -ArgumentList $next -WindowStyle Hidden -RedirectStandardOutput "Z:\logs\time_kernel.out.txt" -RedirectStandardError "Z:\logs\time_kernel.err.txt"
      $switched = $true; $block += "- NEXT FAMILY LAUNCHED: time_kernel_line.py (bagged RBF correction on Time residual)"
      Add-Content -Path $inbox -Value ("[" + $ts + "] dream loops dead with 0 gate passes -> launched next family: time_kernel (Time residual, bagged RBF). Ledgers: Z:\research\overnight_rs\*.jsonl") -Encoding UTF8
    }
  }
  Add-Content -Path $dash -Value ($block -join "`r`n") -Encoding UTF8
  Start-Sleep -Seconds 1800
}
