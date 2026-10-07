from pathlib import Path
import json,re,hashlib,unicodedata
from docx import Document
from pypdf import PdfReader
ROOT=Path(r'D:\AI+钢铁5\按官方模板调整_20261007_192219')
WORK=ROOT/'report_work'
P=ROOT/'staging/AIC-2026-53177580-求放过-复赛-张一涵'
D=P/'AIC-2026-53177580-技术方案.docx'
F=P/'AIC-2026-53177580-技术方案.pdf'
T=P/'AIC-2026-53177580-技术方案.tex'
doc=Document(D); pdf=PdfReader(F)
norm=lambda x:re.sub(r'\s','',unicodedata.normalize('NFKC',x))
pdftext=(WORK/'latex_pdf_mupdf_text.txt').read_text(encoding='utf-8')
# Remove only the rendered running header and standalone page-number lines.
pdftext=re.sub(r'(?m)^2026 第八届全球校园人工智能算法精英大赛\s*$','',pdftext)
pdftext=re.sub(r'(?m)^[1-4]\s*$','',pdftext)
pdfnorm=norm(pdftext)
paragraphs=[x.text for x in doc.paragraphs if x.text]
tablecells=[c.text for t in doc.tables for row in t.rows for c in row.cells]
missing=[x for x in paragraphs+tablecells if norm(x) not in pdfnorm]
old=json.loads((WORK/'final_report_verification.json').read_text(encoding='utf-8'))
log=(WORK/'latex_build/AIC-2026-53177580-技术方案.log').read_text(encoding='utf-8',errors='replace')
tex=T.read_text(encoding='utf-8')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(D)=='4c3985a54d19515bd6e1d889ab97a235c475cc7c0a68ae4733df60d198fc4da3'
checks={
 'docx_unchanged':True,
 'all_docx_paragraphs_and_table_cells_preserved_in_pdf':not missing,
 'standalone_source':not re.search(r'\\(?:includegraphics|include|input|bibliography)\b',tex),
 'no_overfull_boxes':'Overfull' not in log,
 'no_missing_glyphs':'Missing character' not in log,
 'xelatex_completed':bool(re.search(r'Output written on .*\(4 pages\)',log)),
 'latex_final_pdf':pdf.metadata.get('/Producer','').startswith('xdvipdfmx'),
 'no_false_team_work_attribution':not any(s in pdfnorm for s in ['由张一涵完成','张一涵一人','张一涵单独','材料整理由张一涵']),
}
audit={
 'passed':False,
 'tex_sha256':sha(T),
 'pdf_sha256':sha(F),
 'docx_sha256':sha(D),
 'pdf_pages':len(pdf.pages),
 'renderer':'XeLaTeX TeX Live 2026 + xdvipdfmx + bundled Poppler 125 dpi',
 'compiler_executable':r'D:\texlive\2026\bin\windows\xelatex.exe',
 'compile_command':['D:/texlive/2026/bin/windows/xelatex.exe','-no-shell-escape','-interaction=nonstopmode','-halt-on-error','-output-directory=latex_build',T.as_posix()],
 'compile_passes':2,
 'fontset':'Fandol bundled TeX fonts; TeX Gyre Termes',
 'text_verification_extractor':'MuPDF; pypdf font mapping was independently diagnosed as incorrect for Fandol',
 'source_no_external_project_files':checks['standalone_source'],
 'body_han_chars_excluding_title_cover':old['body_han_chars_excluding_title_cover'],
 'checks':checks,
 'missing_docx_text':missing,
 'warnings':re.findall(r'^.*(?:Warning|Underfull|Overfull|Missing character).*$' ,log,re.M),
 'visual_inspection':{'pages':[],'passed':False},
}
(WORK/'latex_report_verification.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(audit,ensure_ascii=False,indent=2))
assert all(checks.values()),'LaTeX PDF gate failed'
