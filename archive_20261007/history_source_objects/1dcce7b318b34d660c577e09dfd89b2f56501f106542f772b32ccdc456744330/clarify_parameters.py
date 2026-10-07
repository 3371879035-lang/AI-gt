from pathlib import Path
import json, hashlib, re
from docx import Document
from docx.text.paragraph import Paragraph
from docx.oxml import OxmlElement

ROOT=Path(r'D:\AI+钢铁5\双份模型补齐_20261007_2000')
W=ROOT/'report_work'; P=ROOT/'staging/AIC-2026-53177580-求放过-复赛-张一涵'
D=P/'AIC-2026-53177580-技术方案.docx'; R=P/'AIC-2026-53177580-README.md'
doc=Document(D)
for p in doc.paragraphs:
    if 'manifest.json' in p.text:
        p.text=p.text.replace('manifest.json','MODEL_MANIFEST.json')
    if p.text.startswith('交付提供三种主要运行模式'):
        p.text += ' 参数由训练数据拟合得到；网络结构、种子、训练预算、融合权重0.70与0.30以及LEVEL为固定配方，两者分别保存。weights模式不将.npz或.npy缓存当作答案输入，参考输出和预期哈希只承担生成结果后的验收。参数训练与固定配方都可在源码和清单中审查，不能笼统表述为完全没有固定常量。'
doc.save(D)
s=R.read_text(encoding='utf-8').replace('manifest.json','MODEL_MANIFEST.json')
anchor='## 七、精简包范围与两种复核材料\n'
table='''
下表把每个最终组件的两套交付材料逐一对应。模型参数是训练后保存的权重或拟合对象，训练入口可以用官方数据重新生成它们；网络结构和融合配方由源码及清单固定，不是逐行硬编码的测试答案。

| 最终组件 | 已训练参数与直接推理入口 | 可复现训练入口 |
|---|---|---|
| Iron | `模型文件与运行环境/iron/pipeline.joblib`；`算法代码/iron_pipeline/run.py predict` | `算法代码/iron_pipeline/run.py train --data-dir <官方数据目录> --model-dir <新模型目录>` |
| E235 | `算法代码/e235_warm_expert/e235_model.joblib` 与必要父对象；`run_requested_e235.py` | `算法代码/e235_warm_expert_train/research/export_requested_e235.py train --data-dir <官方数据目录>`，从本队自训练初始化固定11轮refit |
| 181个时长专家 | `模型文件与运行环境/time/weights/*.pt` 与 `MODEL_MANIFEST.json`；`算法代码/time_pipeline/重训专家/predict_all_experts.py` | `算法代码/time_pipeline/重训专家/retrain_all_experts.py --data-dir <官方数据目录> --work <新预测目录> --model-dir <新权重目录> --workers 16` |

表中短目录名用于易读；实际目录均带 `AIC-2026-53177580-` 前缀，完整可执行命令见第三、六节。

'''
assert anchor in s
s=s.replace(anchor,anchor+table)
s+='''
### 7.4 学得参数、固定配方与预测缓存的区别

Iron 的拟合对象、E235 的学得权重及181个时长专家的 `.pt` 都由本队模型使用官方训练数据拟合得到。时长专家参数文件包含实际训练后的网络权重及推理所需预处理信息，不能用原 `.npy` / `.npz` 预测缓存替代。

架构、成员清单、种子、训练预算、融合系数0.70 / 0.30及水平常量 `LEVEL=126.24783052173914` 属于固定部署配方，并不由每次推理自动重新学习。LEVEL的来源与数值舍入已在第六节说明。材料同时给出学得参数和这些固定规则，不能把有固定规则说成没有训练，也不能笼统宣称代码中没有任何固定常量。

`weights` 模式重新加载真实参数、处理官方特征并生成预测，不把 `.npz` / `.npy` 专家缓存当作输出答案。冻结参考列与预期CSV哈希仅用于验收；先生成预测，再检查一致性，预期哈希不参与拟合、逐样本预测或融合计算。`frozen` 模式才使用专家预测缓存重放历史结果；`full` 则实际执行所述冷训练和暖启动refit。评审应分清这三种能力。
'''
R.write_text(s,encoding='utf-8',newline='\n')
audit=json.loads((W/'report_content_audit.json').read_text(encoding='utf-8'))
body='\n'.join(p.text for p in doc.paragraphs[3:] if p.text)+'\n'+'\n'.join(c.text for t in doc.tables for row in t.rows for c in row.cells)
audit.update(docx_sha256=hashlib.sha256(D.read_bytes()).hexdigest(),readme_sha256=hashlib.sha256(R.read_bytes()).hexdigest(),body_han_chars_excluding_title_cover=len(re.findall(r'[\u4e00-\u9fff]',body)),actual_manifest_filename='MODEL_MANIFEST.json',learned_parameters_and_fixed_recipe_explained=True)
(W/'report_content_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:audit[k] for k in ('docx_sha256','readme_sha256','body_han_chars_excluding_title_cover','actual_manifest_filename')},ensure_ascii=False))
