from pathlib import Path
import json,re,hashlib
from docx import Document
R=Path(r'D:\AI+钢铁5\双份模型补齐_20261007_2000'); W=R/'report_work'; P=R/'staging/AIC-2026-53177580-求放过-复赛-张一涵'
D=P/'AIC-2026-53177580-技术方案.docx'; M=P/'AIC-2026-53177580-README.md'
doc=Document(D)
for p in doc.paragraphs:
    if p.text.startswith('交付提供三种主要运行模式'):
        p.text += ' 为便于分类交付，完整作品材料包之外另提供“训练好的模型参数文件”和“可复现训练脚本及推理代码”两个辅助ZIP，保留相对目录结构，二者需合并到同一作品根使用；主作品材料包仍完整包含代码、参数、报告和结果，不以辅助分包替代。'
doc.save(D)
s=M.read_text(encoding='utf-8')
s+='''
## 八、两个辅助分类分包

正式提交推荐上传完整的 `AIC-2026-53177580-求放过-复赛-作品材料.zip`。完整作品材料包包含所有代码、参数、依赖、报告与最高分结果文件，保证评审解压后可以直接按本README运行。

为方便分别识别“训练好的模型参数文件”和“可复现训练脚本”，完整包旁边另外提供两个辅助ZIP，保留作品根名称和各文件原相对路径，不移动主材料内的已验收文件：

| 辅助ZIP | 内容与边界 |
|---|---|
| `AIC-2026-53177580-训练好的模型参数文件.zip` | 原48个 `.pt` / `.joblib` 参数或拟合对象，加新增181个时长专家 `.pt`，合计229个；包括最终部署参数、必要本队初始化和预处理/父对象，另附必要加载JSON清单。229不是229个独立最终预测模型；预测缓存不归类为参数。 |
| `AIC-2026-53177580-可复现训练脚本及推理代码.zip` | 算法源码、训练及推理入口、requirements、配置、报告和结果，以及明确标为预测缓存的 `.npy` / `.npz` 等辅助文件；不包含 `.pt` / `.joblib`。 |

只拿参数分包没有算法代码，只拿脚本分包没有已训练参数与暖启动所需对象。使用辅助分包时，必须把二者解压合并到同一个作品根目录，再运行上述命令。两个辅助ZIP位于完整作品材料包之外，不是主包内部的必需依赖；不要只上传其中一个分包。主包的参数、代码和文件路径保持完整。
'''
M.write_text(s,encoding='utf-8',newline='\n')
a=json.loads((W/'report_content_audit.json').read_text(encoding='utf-8'))
body='\n'.join(p.text for p in doc.paragraphs[3:] if p.text)+'\n'+'\n'.join(c.text for t in doc.tables for row in t.rows for c in row.cells)
a.update(docx_sha256=hashlib.sha256(D.read_bytes()).hexdigest(),readme_sha256=hashlib.sha256(M.read_bytes()).hexdigest(),body_han_chars_excluding_title_cover=len(re.findall(r'[\u4e00-\u9fff]',body)),optional_two_split_packages_described=True)
(W/'report_content_audit.json').write_text(json.dumps(a,ensure_ascii=False,indent=2),encoding='utf-8')
print(a['docx_sha256'])
