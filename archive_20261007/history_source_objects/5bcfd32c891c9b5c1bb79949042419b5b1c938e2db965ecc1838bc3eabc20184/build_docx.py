import re, sys
from pathlib import Path
from docx import Document
from docx.shared import Pt
src = Path(r'X:\work\repro\report_text.txt').read_text(encoding='utf-8')
TITLE = "2026AIC AI+钢铁 高炉铁次预测复赛技术报告"
SUB = "队伍名称：求放过    复赛线上成绩：96.5116（synthetic_round2_v2，322 样本）"
doc = Document()
st = doc.styles['Normal']; st.font.name = '宋体'; st.font.size = Pt(10.5)
doc.add_heading(TITLE, level=0); doc.add_paragraph(SUB)
for line in src.splitlines():
    line = line.strip()
    if not line: continue
    if line.startswith('# '): doc.add_heading(line[2:], level=1)
    elif line.startswith('- '): doc.add_paragraph(line[2:], style='List Bullet')
    else: doc.add_paragraph(line)
out = Path(sys.argv[1])
out.parent.mkdir(parents=True, exist_ok=True)
doc.save(out)
print('OK', out, out.stat().st_size, 'bytes')
print('zh_chars =', len(re.findall(r'[\u4e00-\u9fff]', src + TITLE + SUB)), 'total_chars =', len(src))
