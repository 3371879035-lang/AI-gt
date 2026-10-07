from pathlib import Path
from docx import Document
import json,re,hashlib
R=Path(r'D:\AI+钢铁5\双份模型补齐_20261007_2000'); W=R/'report_work'; P=R/'staging/AIC-2026-53177580-求放过-复赛-张一涵'
D=P/'AIC-2026-53177580-技术方案.docx'; M=P/'AIC-2026-53177580-README.md'
s=M.read_text(encoding='utf-8')
assert '算法源码、训练及推理入口、requirements、配置、报告和结果，以及' in s
s=s.replace('算法源码、训练及推理入口、requirements、配置、报告和结果，以及','算法源码、训练及推理入口、requirements、配置，以及')
s=s.replace('两个辅助ZIP位于完整作品材料包之外，不是主包内部的必需依赖；不要只上传其中一个分包。主包的参数、代码和文件路径保持完整。','两个辅助ZIP合并后恢复完整的“算法代码”和“模型文件与运行环境”目录树，未包含作品根README、技术报告和“赛题结果文档”目录；这三类文件由正式完整作品材料包提供。辅助ZIP位于完整作品材料包之外，不是主包内部的必需依赖，不要只上传其中一个分包。主包的参数、代码和文件路径保持完整。')
M.write_text(s,encoding='utf-8',newline='\n')
doc=Document(D)
for p in doc.paragraphs:
    if p.text.startswith('交付提供三种主要运行模式'):
        p.text=p.text.replace('二者需合并到同一作品根使用；主作品材料包仍完整包含代码、参数、报告和结果，不以辅助分包替代。','二者合并后恢复算法代码与模型环境目录；作品根README、技术报告和评分结果由正式完整作品材料包提供，不能用辅助分包替代主包。')
doc.save(D)
a=json.loads((W/'report_content_audit.json').read_text(encoding='utf-8'))
body='\n'.join(p.text for p in doc.paragraphs[3:] if p.text)+'\n'+'\n'.join(c.text for t in doc.tables for row in t.rows for c in row.cells)
a.update(docx_sha256=hashlib.sha256(D.read_bytes()).hexdigest(),readme_sha256=hashlib.sha256(M.read_bytes()).hexdigest(),body_han_chars_excluding_title_cover=len(re.findall(r'[\u4e00-\u9fff]',body)),aux_split_scope='algorithm+model trees only; root README/report/result files only in main complete package')
(W/'report_content_audit.json').write_text(json.dumps(a,ensure_ascii=False,indent=2),encoding='utf-8')
print(a['readme_sha256'])
