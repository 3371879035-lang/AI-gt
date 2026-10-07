$ErrorActionPreference = 'Stop'
$taskDocx = 'D:\AI+钢铁5\按官方模板调整_20261007_192219\staging\AIC-2026-53177580-求放过-复赛-张一涵\AIC-2026-53177580-技术方案.docx'
$taskPdf = 'D:\AI+钢铁5\按官方模板调整_20261007_192219\staging\AIC-2026-53177580-求放过-复赛-张一涵\AIC-2026-53177580-技术方案.pdf'
$taskWord = $null
$taskDocument = $null
try {
  $taskWord = New-Object -ComObject Word.Application
  $taskWord.Visible = $false
  $taskWord.DisplayAlerts = 0
  $taskDocument = $taskWord.Documents.Open($taskDocx, $false, $true)
  $taskDocument.Repaginate()
  $taskPages = $taskDocument.ComputeStatistics(2)
  $taskDocument.ExportAsFixedFormat($taskPdf, 17)
  [PSCustomObject]@{ renderer='Microsoft Word COM ExportAsFixedFormat'; pages=$taskPages; pdf=$taskPdf } | ConvertTo-Json
} finally {
  if ($null -ne $taskDocument) {
    try { $taskDocument.Close(0) } catch { Write-Verbose ('Document closed before cleanup: ' + $_.Exception.Message) }
    [void][Runtime.InteropServices.Marshal]::ReleaseComObject($taskDocument)
  }
  if ($null -ne $taskWord) {
    try { $taskWord.Quit() } catch { Write-Verbose ('Word exited before cleanup: ' + $_.Exception.Message) }
    [void][Runtime.InteropServices.Marshal]::ReleaseComObject($taskWord)
  }
}
