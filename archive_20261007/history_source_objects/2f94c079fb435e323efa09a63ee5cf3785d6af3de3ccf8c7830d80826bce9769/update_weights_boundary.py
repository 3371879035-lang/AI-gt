from pathlib import Path
import json, hashlib, re
from docx import Document
R=Path(r'D:\AI+钢铁5\双份模型补齐_20261007_2000'); W=R/'report_work'; P=R/'staging/AIC-2026-53177580-求放过-复赛-张一涵'
D=P/'AIC-2026-53177580-技术方案.docx'; M=P/'AIC-2026-53177580-README.md'
doc=Document(D)
for p in doc.paragraphs:
    if p.text.startswith('交付提供三种主要运行模式'):
        p.text=p.text.replace('weights模式不将.npz或.npy缓存当作答案输入，参考输出和预期哈希只承担生成结果后的验收。', 'weights模式要求新或空工作目录，不读取随包冻结预测缓存；只加载参数和官方特征重新推理，预期CSV哈希仅承担生成结果后的验收。')
doc.save(D)
s=M.read_text(encoding='utf-8')
s=s.replace('`weights` 模式重新加载真实参数、处理官方特征并生成预测，不把 `.npz` / `.npy` 专家缓存当作输出答案。冻结参考列与预期CSV哈希仅用于验收；先生成预测，再检查一致性，预期哈希不参与拟合、逐样本预测或融合计算。', '`weights` 模式要求工作目录为新目录或空目录；它重新加载真实参数、处理官方特征并生成预测，不读取随包冻结预测缓存。其产生的 `.npy` 是当次参数推理输出，不是随包缓存。预期CSV哈希只用于结果生成后的验收，不参与拟合、逐样本预测或融合计算。')
M.write_text(s,encoding='utf-8',newline='\n')
a=json.loads((W/'report_content_audit.json').read_text(encoding='utf-8'))
body='\n'.join(p.text for p in doc.paragraphs[3:] if p.text)+'\n'+'\n'.join(c.text for t in doc.tables for row in t.rows for c in row.cells)
a.update(docx_sha256=hashlib.sha256(D.read_bytes()).hexdigest(),readme_sha256=hashlib.sha256(M.read_bytes()).hexdigest(),body_han_chars_excluding_title_cover=len(re.findall(r'[\u4e00-\u9fff]',body)),weights_input_boundary='new or empty work; no reading bundled frozen prediction caches; expected CSV hash is only post-inference validation')
(W/'report_content_audit.json').write_text(json.dumps(a,ensure_ascii=False,indent=2),encoding='utf-8')
print(a['docx_sha256'])
