from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from pathlib import Path
import re
FONT=r"C:\Windows\Fonts\simhei.ttf"
pdfmetrics.registerFont(TTFont("SimHei",FONT))
R=Path(r"D:\AI+钢铁5\复赛提交文档")
src=R/"04_复现说明与审计"/"技术报告_源文本.txt"
out=R/"AIC-2026-53177580-技术报告.pdf"
title=ParagraphStyle("t",fontName="SimHei",fontSize=18,leading=24,spaceAfter=10)
h=ParagraphStyle("h",fontName="SimHei",fontSize=13,leading=20,spaceBefore=10,spaceAfter=6)
body=ParagraphStyle("b",fontName="SimHei",fontSize=10,leading=17,firstLineIndent=20)
doc=SimpleDocTemplate(str(out),pagesize=A4,leftMargin=22*mm,rightMargin=22*mm,topMargin=20*mm,bottomMargin=18*mm,title="技术报告")
flow=[]
n=0
for line in src.read_text(encoding="utf-8").splitlines():
    if not line.strip(): continue
    kind,_,text=line.partition("|")
    text=text.replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")
    if kind=="h0": flow.append(Paragraph(text,title))
    elif kind.startswith("h"): flow.append(Paragraph(text,h))
    else:
        flow.append(Paragraph(text,body)); n+=1
doc.build(flow)
print("生成",out,out.stat().st_size,"字节  正文段数",n)
