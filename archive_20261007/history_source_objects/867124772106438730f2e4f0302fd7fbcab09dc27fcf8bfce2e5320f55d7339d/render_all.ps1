$ErrorActionPreference = 'Stop'
$taskWork = 'D:\AI+钢铁5\双份模型补齐_20261007_2000\report_work'
$taskSource = 'D:/AI+钢铁5/双份模型补齐_20261007_2000/staging/AIC-2026-53177580-求放过-复赛-张一涵/AIC-2026-53177580-技术方案.tex'
$taskBundlePython = 'C:\Users\huani\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
Set-Location -LiteralPath $taskWork
& $taskBundlePython -X utf8 (Join-Path $taskWork 'build_latex_report.py')
if ($LASTEXITCODE -ne 0) { throw 'LaTeX source authoring failed' }
& (Join-Path $taskWork 'export_word_qa.ps1')
foreach ($taskPass in 1,2) {
 & 'D:\texlive\2026\bin\windows\xelatex.exe' -no-shell-escape -interaction=nonstopmode -halt-on-error -output-directory=latex_build $taskSource > (Join-Path $taskWork "latex_build\compile_pass${taskPass}_stdout.txt")
 if ($LASTEXITCODE -ne 0) { Get-Content -LiteralPath (Join-Path $taskWork "latex_build\compile_pass${taskPass}_stdout.txt") -Tail 40; throw "XeLaTeX pass $taskPass failed" }
}
Copy-Item -LiteralPath (Join-Path $taskWork 'latex_build\AIC-2026-53177580-技术方案.pdf') -Destination 'D:\AI+钢铁5\双份模型补齐_20261007_2000\staging\AIC-2026-53177580-求放过-复赛-张一涵\AIC-2026-53177580-技术方案.pdf' -Force
& 'C:\Users\huani\.cache\codex-runtimes\codex-primary-runtime\dependencies\native\poppler\Library\bin\pdftoppm.exe' -png -r 125 (Join-Path $taskWork 'docx_visual_qa.pdf') (Join-Path $taskWork 'render_docx\page')
if ($LASTEXITCODE -ne 0) { throw 'Word PDF rendering failed' }
& 'C:\Users\huani\.cache\codex-runtimes\codex-primary-runtime\dependencies\native\poppler\Library\bin\pdftoppm.exe' -png -r 125 (Join-Path $taskWork 'latex_build\AIC-2026-53177580-技术方案.pdf') (Join-Path $taskWork 'render_latex\page')
if ($LASTEXITCODE -ne 0) { throw 'LaTeX PDF rendering failed' }
& 'D:\python\python.exe' -X utf8 -c "from pathlib import Path; import fitz; p=Path(r'D:\AI+钢铁5\双份模型补齐_20261007_2000'); pdf=fitz.open(p/'staging/AIC-2026-53177580-求放过-复赛-张一涵/AIC-2026-53177580-技术方案.pdf'); (p/'report_work/latex_pdf_mupdf_text.txt').write_text('\n'.join(x.get_text() for x in pdf),encoding='utf-8')"
if ($LASTEXITCODE -ne 0) { throw 'PDF extraction failed' }
& $taskBundlePython -X utf8 (Join-Path $taskWork 'verify_reports.py')
if ($LASTEXITCODE -ne 0) { throw 'Report text gate failed' }
