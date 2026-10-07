from pathlib import Path
from docx import Document
from docx.shared import Pt
import re
src=Path(r"D:\AI+钢铁5\_备份_完整版_复赛提交文档\04_复现说明与审计\技术报告_源文本.txt")
N=Path(r"D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-张一涵")
t=src.read_text(encoding="utf-8")
add=("p|从零重训覆盖：铁次模型（AIC-2026-53177580-代码工程/iron_pipeline，冷训练约 45 秒，铁列 max abs diff = 0）、"
     "181 个时长专家（time_pipeline/重训专家，约 8–10 分钟，181/181 逐位一致）、"
     "E235 暖专家（e235_warm_expert_train，约 3 分钟；两次独立重训的预测列逐字节一致，sha256 0208ac20…）。"
     "三部分均可由官方数据在离线 CPU 环境从零重训，重训后组装结果与提交文件逐字节一致。")
if "从零重训覆盖" not in t:
    t=t.rstrip()+chr(10)+add+chr(10); src.write_text(t,encoding="utf-8"); print("报告源文本已补充")
# docx
out=N/"AIC-2026-53177580-技术方案.docx"
d=Document(); st=d.styles["Normal"]; st.font.name="Microsoft YaHei"; st.font.size=Pt(10.5); cjk=0
for line in t.splitlines():
    if not line.strip(): continue
    k,_,txt=line.partition("|"); cjk+=len(re.findall(r"[\u4e00-\u9fff]",txt))
    if k=="h0": d.add_heading(txt,0)
    elif k.startswith("h"): d.add_heading(txt,int(k[1]))
    else:
        q=d.add_paragraph(txt); q.paragraph_format.first_line_indent=Pt(21)
d.save(out); print("docx 中文字符",cjk)
# pdf
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph
pdfmetrics.registerFont(TTFont("SimHei",r"C:\Windows\Fonts\simhei.ttf"))
title=ParagraphStyle("t",fontName="SimHei",fontSize=18,leading=24,spaceAfter=10)
h=ParagraphStyle("h",fontName="SimHei",fontSize=13,leading=20,spaceBefore=10,spaceAfter=6)
body=ParagraphStyle("b",fontName="SimHei",fontSize=10,leading=17,firstLineIndent=20)
doc=SimpleDocTemplate(str(N/"AIC-2026-53177580-技术方案.pdf"),pagesize=A4,leftMargin=22*mm,rightMargin=22*mm,topMargin=20*mm,bottomMargin=18*mm)
flow=[]
for line in t.splitlines():
    if not line.strip(): continue
    k,_,txt=line.partition("|"); txt=txt.replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")
    flow.append(Paragraph(txt,title if k=="h0" else (h if k.startswith("h") else body)))
doc.build(flow); print("pdf 已重生成")
