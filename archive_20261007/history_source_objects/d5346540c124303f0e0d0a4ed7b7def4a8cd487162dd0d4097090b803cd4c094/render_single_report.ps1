$ErrorActionPreference = 'Stop'
$taskWork='D:\AI+钢铁5\单包分类交付_20261007_203744\report_work'
$taskTex='D:/AI+钢铁5/单包分类交付_20261007_203744/report_work/AIC-2026-53177580-技术方案.tex'
$taskPdf='D:\AI+钢铁5\单包分类交付_20261007_203744\staging\AIC-2026-53177580-求放过-复赛-张一涵\AIC-2026-53177580-技术方案.pdf'
Set-Location -LiteralPath $taskWork
New-Item -ItemType Directory -Path (Join-Path $taskWork 'latex_build') -Force | Out-Null
New-Item -ItemType Directory -Path (Join-Path $taskWork 'render_latex') -Force | Out-Null
foreach ($taskPass in 1,2) {
 & 'D:\texlive\2026\bin\windows\xelatex.exe' -no-shell-escape -interaction=nonstopmode -halt-on-error -output-directory=latex_build $taskTex > (Join-Path $taskWork "latex_build\compile_pass${taskPass}_stdout.txt")
 if ($LASTEXITCODE -ne 0) { throw "XeLaTeX pass $taskPass failed" }
}
Copy-Item -LiteralPath (Join-Path $taskWork 'latex_build\AIC-2026-53177580-技术方案.pdf') -Destination $taskPdf -Force
& 'C:\Users\huani\.cache\codex-runtimes\codex-primary-runtime\dependencies\native\poppler\Library\bin\pdftoppm.exe' -png -r 125 $taskPdf (Join-Path $taskWork 'render_latex\page')
if ($LASTEXITCODE -ne 0) { throw 'PDF rendering failed' }
& 'D:\python\python.exe' -X utf8 -c "from pathlib import Path;import fitz;p=Path(r'D:\AI+钢铁5\单包分类交付_20261007_203744');pdf=fitz.open(p/'staging/AIC-2026-53177580-求放过-复赛-张一涵/AIC-2026-53177580-技术方案.pdf');(p/'report_work/latex_pdf_mupdf_text.txt').write_text('\n'.join(x.get_text() for x in pdf),encoding='utf-8')"
if ($LASTEXITCODE -ne 0) { throw 'PDF extraction failed' }
