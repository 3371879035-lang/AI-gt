from pathlib import Path
from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
import json,hashlib
R=Path(r'D:\AI+钢铁5\双份模型补齐_20261007_2000'); W=R/'report_work'; P=R/'staging/AIC-2026-53177580-求放过-复赛-张一涵'
D=P/'AIC-2026-53177580-技术方案.docx'
doc=Document(D)
doc.styles['Normal'].paragraph_format.space_after=Pt(3)
doc.styles['Normal'].paragraph_format.line_spacing=1.10
for t in doc.tables:
    for row in t.rows:
        for i,c in enumerate(row.cells):
            for p in c.paragraphs:
                p.paragraph_format.first_line_indent=Pt(0)
                p.paragraph_format.space_after=Pt(0)
                p.paragraph_format.line_spacing=1.05
                p.alignment=WD_ALIGN_PARAGRAPH.LEFT
                for run in p.runs: run.font.size=Pt(8.5)
doc.save(D)
a=json.loads((W/'report_content_audit.json').read_text(encoding='utf-8'))
a['docx_sha256']=hashlib.sha256(D.read_bytes()).hexdigest()
(W/'report_content_audit.json').write_text(json.dumps(a,ensure_ascii=False,indent=2),encoding='utf-8')
print(a['docx_sha256'])
