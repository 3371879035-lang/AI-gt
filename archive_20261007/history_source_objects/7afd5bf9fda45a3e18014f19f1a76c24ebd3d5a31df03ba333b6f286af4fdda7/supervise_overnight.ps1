$dash = "Z:\DASHBOARD_OVERNIGHT.md"
$stateFile = "Z:\research\overnight_rs\supervisor_state.json"
$lines = @(
  @{ name="iron"; match="iron_line.py"; out="Z:\logs\iron3.out.txt"; err="Z:\logs\iron3.err.txt"; cmd=@("Z:\driver\iron_line.py") },
)
$ledgers = @("Z:\research\overnight_rs\iron_ledger.jsonl","Z:\research\dream_loop\ledger_absolute.jsonl","Z:\research\dream_loop\ledger_squared.jsonl")
while ((Get-Date) -lt (Get-Date "2026-09-30 10:00")) {
  $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
  $procs = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue
  $st = if (Test-Path $stateFile) { Get-Content $stateFile -Raw | ConvertFrom-Json } else { [pscustomobject]@{} }
  $block = @("", "## supervisor $ts")
  foreach ($L in $lines) {
    $alive = @($procs | Where-Object { $_.CommandLine -like ("*" + $L.match + "*") }).Count
    if ($alive -eq 0) {
      $n = 0; if ($st.PSObject.Properties.Name -contains $L.name) { $n = [int]$st.$($L.name) }
      if ($n -lt 3) {
        Start-Process -FilePath python -ArgumentList $L.cmd -WindowStyle Hidden -RedirectStandardOutput $L.out -RedirectStandardError $L.err
        $n = $n + 1; $st | Add-Member -NotePropertyName $L.name -NotePropertyValue $n -Force
        $block += ("- {0}: DEAD -> restarted (#{1})" -f $L.name, $n)
      } else { $block += ("- {0}: DEAD -> restart budget exhausted" -f $L.name) }
    } else { $block += ("- {0}: alive x{1}" -f $L.name, $alive) }
    if (Test-Path $L.out) { $last = (Get-Content $L.out -Tail 1 -ErrorAction SilentlyContinue); if ($last) { $block += ("  last: " + $last.Substring(0,[Math]::Min(150,$last.Length))) } }
  }
  $ready = @()
  foreach ($lf in $ledgers) {
    if (Test-Path $lf) {
      $recs = Get-Content $lf | ForEach-Object { try { $_ | ConvertFrom-Json } catch {} }
      $g = @($recs | Where-Object { $_.gate -and $_.baseline -eq 'v20y_pipeline' -and ($_.PSObject.Properties.Name -contains 'level') -and [math]::Abs([double]$_.level) -lt 0.01 })
      $b = $recs | Sort-Object sel_mean | Select-Object -First 1
      $block += ("- {0}: {1} evaluated, {2} passed gate; best sel={3} conf={4}" -f (Split-Path $lf -Leaf), @($recs).Count, $g.Count, $b.sel_mean, $b.conf_mean)
      if ($g.Count -gt 0) { $ready += ($g | Sort-Object sel_mean | Select-Object -First 1) }
    }
  }
  if ($ready.Count -gt 0) {
    $md = @("# READY (auto-written by supervisor) " + $ts,
            "Gate = selection >=8/10 AND confirmation 5/5 AND |level|<0.01s. LOCAL dev signal only, NOT an official score.",
            "T2 96.5116 remains champion; nothing is submitted automatically.", "")
    foreach ($r in $ready) { $md += ("- " + ($r | ConvertTo-Json -Compress -Depth 6)) }
    $md += "", "Morning actions: (1) re-run the passing arm on the true strong parent, (2) if it still passes, build the 322-row deployment prediction, freeze kit + assemble.py, verify byte-identical rerun, then ask the user before submitting."
    Set-Content -Path "Z:\READY.md" -Value ($md -join "`r`n") -Encoding UTF8
    $block += "- READY marker written (Z:\READY.md)"
  }
  if ((Get-Date) -gt (Get-Date "2026-09-30 09:30")) {
    $procs | Where-Object { $_.CommandLine -like "*dream_loop.py*" -or $_.CommandLine -like "*iron_line.py*" } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    $block += "- 09:30 reached: training lines stopped"
  }
  Add-Content -Path $dash -Value ($block -join "`r`n") -Encoding UTF8
  if (Test-Path $stateFile) { $st | ConvertTo-Json -Compress | Set-Content $stateFile -Encoding UTF8 }
  Start-Sleep -Seconds 1200
}
Add-Content -Path $dash -Value ("`r`n## supervisor stopped " + (Get-Date -Format "HH:mm:ss")) -Encoding UTF8


