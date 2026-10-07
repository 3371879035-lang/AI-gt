from docx import Document
from docx.shared import Pt
import re
src=r"D:\AI+钢铁5\复赛提交文档\04_复现说明与审计\技术报告_源文本.txt"
out=r"D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-技术报告.docx"
d=Document()
st=d.styles["Normal"]; st.font.name="Microsoft YaHei"; st.font.size=Pt(10.5)
cjk=0; total=0
for line in open(src,encoding="utf-8"):
    line=line.rstrip("\n")
    if not line.strip(): continue
    kind,_,text=line.partition("|")
    total+=len(text); cjk+=len(re.findall(r"[\u4e00-\u9fff]",text))
    if kind=="h0": d.add_heading(text,0)
    elif kind.startswith("h"): d.add_heading(text,int(kind[1]))
    else:
        para=d.add_paragraph(text); para.paragraph_format.first_line_indent=Pt(21)
d.save(out)
print("生成:",out)
print("中文字符数:",cjk,"达标(>=3000):",cjk>=3000)