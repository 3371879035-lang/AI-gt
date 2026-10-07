from pathlib import Path
import re, json, hashlib
from docx import Document

ROOT = Path(r'D:\AI+钢铁5\双份模型补齐_20261007_2000')
WORK = ROOT/'report_work'
P = ROOT/'staging/AIC-2026-53177580-求放过-复赛-张一涵'
D = P/'AIC-2026-53177580-技术方案.docx'
R = P/'AIC-2026-53177580-README.md'
doc = Document(D)
updates = {
 '时长侧保留181个明确': '时长侧保留181个明确列入清单的神经专家，包括141个历史配置与种子成员，以及40个独立种子成员。基础配方为分布神经网络，使用加性骨干与乘积交互，宽度16、深度2，学习率0.001、权重衰减0.003、批大小256；分位数辅助任务采用0.1、0.5和0.9。输入选取压差、炉喉温度、热风温度、煤比、焦比和铁口等十个工况特征，并包含煤比与质量、下部压差与焦比、上部压差与焦比三对乘积。最终训练参数逐成员保存于“AIC-2026-53177580-模型文件与运行环境/time/weights”，该目录含181个.pt文件和manifest.json。',
 '181个成员并非全部': '181个成员并非全部使用完全相同配置。train_time_expert.py按cfgpool、xpool和poolT家族读取冻结的变体与种子，配方差异包括容量、正则、训练预算、辅助分位数、输入扰动或平均参数。训练过程按既定内部分折和早停规则确定轮数；重训时保持原规则。retrain_all_experts.py负责按清单并行重训，输出各成员预测、独立日志，并通过--model-dir指定目录导出真实模型参数。predict_all_experts.py加载这些参数和必要预处理对象推理，不执行神经网络训练。并行只改变执行顺序，不改变种子、数据行序或聚合成员。',
 '每条测试样本取181': '每条测试样本取181个专家预测的中位数。中位数能减弱少数成员的异常输出，但不能据此宣称预测区间已经校准。本材料同时交付181份已训练参数及其可复现训练脚本、配置和种子，评审可直接加载参数，也可用官方数据重新训练后逐成员比对。模型目录time下的.npz与.npy仍是冻结预测缓存，用于快速重放和重训验收；它们不是神经网络参数。manifest.json用于记录成员对应关系与文件哈希，不能代替参数文件本身。',
 '交付提供两条运行路径': '交付提供三种主要运行模式。默认--mode weights直接加载Iron、E235和181个时长专家的已训练参数，以官方测试特征重新推理；--mode frozen保留专家预测缓存重放；--mode full重新冷训练Iron和181个专家，并从本队初始化暖启动再训练E235，最后组装CSV。端到端入口为算法代码目录的reproduce_end_to_end.py。每种模式分别使用新的--work目录，避免把恢复已有产物误作首次训练或首次参数推理。具体安装命令和参数见根目录README。',
 '2026年10月7日的独立复现': '2026年10月7日的独立复现使用全新Python环境、全新解压目录和新的输出目录。此前完整训练路径运行完成，铁列、E235列及181个成员预测均通过对应检查，最终CSV与原提交逐字节相同；工程测试为13项通过、2项跳过。新增的181份参数推理路径以同一成员清单、同一测试样本顺序和原提交CSV哈希作为验收条件。验收分别检查参数文件、重新推理的成员预测与最终组装结果，不把读取缓存视作参数推理通过。运行成本取决于CPU和并行度，既往完整训练约九分钟，该时间只说明当次环境，不承诺其他机器相同耗时。',
 '第三，把模型交付': '第三，把模型交付与实验可追溯性合并设计。Iron、E235和181个时长专家均有最终已训练参数及对应训练入口，必要的本队初始化和预处理对象同时保留；专家预测缓存明确标识，输入与参数通过清单和哈希对应。参数加载推理与独立环境重新训练分别验收后，再组装提交文件。通过这种交付方式，评审可以检查单列、单成员和最终CSV，避免只能复现某个不断增长的研究缓存。',
 '第四个问题是暖启动': '第四个问题是暖启动训练的解释和交付边界。E235依赖本队训练的初始化专家与教师对象，只提供最终joblib或只提供训练入口都会让来源不完整。材料同时提交这些参数、清单、源码和训练前置，并注明11轮再训练路径。181个时长专家另行补齐独立最终参数与导出、加载入口，使参数交付和训练脚本交付都覆盖最终组件。缓存只承担快速重放和验收作用；加载参数推理、从参数暖启动重训、从随机初始化重训是不同能力，报告按实际完成范围描述。',
}
seen = set()
for para in doc.paragraphs:
    for prefix, value in updates.items():
        if para.text.startswith(prefix):
            assert prefix not in seen, prefix
            para.text = value
            seen.add(prefix)
assert seen == set(updates), set(updates)-seen
for table in doc.tables:
    for row in table.rows:
        for cell in row.cells:
            if cell.text == '整理算法、参数和训练脚本，按官方七章模板调整报告及材料目录。':
                cell.text = '整理算法、参数和训练脚本，按参考大纲调整报告及材料目录，补齐181专家参数。'
doc.save(D)
all_text = '\n'.join(p.text for p in doc.paragraphs if p.text) + '\n' + '\n'.join(c.text for t in doc.tables for row in t.rows for c in row.cells)
body = '\n'.join(p.text for p in doc.paragraphs[3:] if p.text) + '\n' + '\n'.join(c.text for t in doc.tables for row in t.rows for c in row.cells)
overview = next(p.text for i,p in enumerate(doc.paragraphs) if i>3 and p.style.name=='Normal')
assert len(re.findall(r'[\u4e00-\u9fff]', body)) >= 3000
assert not any(s in all_text for s in ['由张一涵完成','张一涵一人','张一涵单独'])

s=R.read_text(encoding='utf-8-sig')
s=s.replace('│   ├─ time/experts_full_time.npz（141 专家预测）、expert_keys.json、poolT/t_500001..500040.npy（40 专家预测）、e235_time_package_result.csv（冻结时间列）', '│   ├─ time/weights/*.pt（181 份最终参数）、manifest.json（成员与哈希清单）\n│   ├─ time/experts_full_time.npz（141 专家预测缓存）、expert_keys.json、poolT/t_500001..500040.npy（40 专家预测缓存）、e235_time_package_result.csv（冻结时间列）')
s=s.replace('train_time_expert.py、retrain_all_experts.py、data_io.py、distribution_x.py', 'train_time_expert.py、retrain_all_experts.py、predict_all_experts.py、data_io.py、distribution_x.py')
s=s.replace('全部模型为本队自训练、随机初始化，\n  不含任何外部预训练权重', '全部参数由本队训练；Iron 和 181 个时长专家可冷训练，E235 从随包本队初始化固定 11 轮暖启动 refit，\n  不含任何外部预训练权重')
s=s.replace('### 4) 全量从零校验', '### 4) 铁侧与专家冷训练输出校验')
s=s.replace('### 6) 一条命令完成「全链从零重训」（铁模型 + 181 专家 + E235 暖专家）', '### 6) 一条命令完成完整训练链（Iron 与 181 专家冷训练，E235 暖启动 refit）')
s=s.replace('## 六、端到端复现（官方四表 → 最终结果，一条命令）', '## 六、端到端复现（三种主要模式）')
start=s.index('```bash\npython AIC-2026-53177580-算法代码/reproduce_end_to_end.py', s.index('## 六、'))
end=s.index('### 关于水平锚定常量 LEVEL',start)
s=s[:start]+'''默认模式为 `weights`，使用 Iron、E235 与 181 个时长专家的真实已训练参数重新推理。`frozen` 是缓存重放对照，`full` 执行完整训练链；三条路径使用不同且原先不存在的工作目录。以下命令从作品根目录运行：

```bash
python AIC-2026-53177580-算法代码/reproduce_end_to_end.py --data-dir <官方数据目录> --mode weights --work ./_weights_check
python AIC-2026-53177580-算法代码/reproduce_end_to_end.py --data-dir <官方数据目录> --mode frozen --work ./_frozen_check
python AIC-2026-53177580-算法代码/reproduce_end_to_end.py --data-dir <官方数据目录> --mode full --workers 16 --work ./_full_check
```

三种模式均应生成 322 行 `result.csv`，并由入口检查其 SHA-256 是否为 `bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28`。仅写出 `result.csv` 不足以证明通过；进程必须返回成功，哈希比较必须为 True。

| 模式 | Iron | E235 | 181 个时长专家 |
|---|---|---|---|
| `weights`（默认） | 加载 `iron/pipeline.joblib` 推理 | 加载 `e235_model.joblib` 与必要父对象推理 | `predict_all_experts.py` 加载 `time/weights/*.pt` 推理 |
| `frozen` | 原 E235 链路参数推理与冻结铁列核对 | 参数推理与冻结时间列核对 | 读取 `.npz` / `.npy` 冻结预测缓存 |
| `full` | 从官方训练数据冷训练并推理 | 从随包本队初始化固定 11 轮 refit，再推理 | 从官方训练数据冷训练，导出参数并预测 |

三种模式都采用逐样本中位数、E235 0.70 / 中位数 0.30 融合与固定水平对齐。缓存只用于 `frozen` 和验收参照，不能把缓存重放的成功登记为全部参数加载推理成功。保留的 `retrain` 兼容模式只重训 181 个专家，不能等同于 `full`。

'''+s[end:]
s=s.replace('本包保留当前提交版本的算法源码、Iron/E235/T2真实参数及预处理对象、181时间专家的可复现训练脚本、必要训练前置、核心来源证据和结果文件。', '本包同时保留当前提交版本各最终组件的已训练参数及可复现训练脚本：Iron、E235、181个时长专家均有参数推理和训练入口；必要 T2 父对象、初始化、训练前置、来源证据与结果文件一并保留。')
s=s.replace('合计保留 48 个 `.pt` / `.joblib` 参数或拟合对象文件，包含部署参数与训练前置。此数目不是“48 个独立最终模型”，也不包括下节说明的预测数组。', '原 48 个 `.pt` / `.joblib` 参数或拟合对象文件全部保留，新增 181 个时长专家 `.pt`，合计 229 个参数或拟合对象文件；其中包含最终部署组件和训练前置，并非 229 个独立最终模型。`time/weights/manifest.json` 为成员与哈希清单，不计入参数数量；下节的预测数组也不计入参数数量。')
table_anchor='| `AIC-2026-53177580-算法代码/e235_warm_expert/e235_model.joblib` | 1 | 已训练的 E235 暖专家组合模型；`e235_warm_expert/run_requested_e235.py` 加载本文件推理。 |'
assert table_anchor in s
s=s.replace(table_anchor,table_anchor+'\n| `AIC-2026-53177580-模型文件与运行环境/time/weights/*.pt` | 181 | 每个时长专家独立的最终已训练参数与推理所需对象；`predict_all_experts.py` 按 `manifest.json` 加载推理。不是冻结预测数组。 |')
s=s.replace('默认产出 181 个 `.npy` 预测文件及 `RETRAIN_REPORT.json`。本包以可复现训练脚本交付这 181 个专家，没有把预测数组当作 181 份参数权重。', '产出 181 个 `.npy` 预测文件及 `RETRAIN_REPORT.json`；传入 `--model-dir` 还会导出 181 份真实 `.pt` 参数及清单。本包同时提交这些参数和训练脚本，预测数组仍只作缓存与验收参照。')
s=s.replace('181时间专家的 npz/npy 是预测缓存和验收参照，不能作为181份模型权重。默认 --mode frozen 使用 E235 参数推理与专家冻结预测组装；--mode full 在新工作目录实际重训 Iron、181专家，并对 E235 做固定11轮暖启动 refit。', '181时间专家的 npz/npy 是预测缓存和验收参照，不能作为181份模型权重。默认 `--mode weights` 加载三类最终组件参数重新推理；`--mode frozen` 保留专家缓存重放；`--mode full` 在新工作目录实际冷训练 Iron 和 181 专家，并对 E235 做固定 11 轮暖启动 refit。')
s=s.replace('python AIC-2026-53177580-算法代码/time_pipeline/重训专家/retrain_all_experts.py --data-dir <官方数据目录> --workers 16', 'python AIC-2026-53177580-算法代码/time_pipeline/重训专家/retrain_all_experts.py --data-dir <官方数据目录> --workers 16 --work ./_retrain_all --model-dir ./_expert_weights')
s=s.replace('| 输入 | `AIC-2026-53177580-模型文件与运行环境/iron/pipeline.joblib` | 铁次模型 |', '| 输入 | `AIC-2026-53177580-模型文件与运行环境/iron/pipeline.joblib` | 铁次模型 |\n| 输入 | `AIC-2026-53177580-模型文件与运行环境/time/weights/*.pt` | 181 个时长专家真实已训练参数，默认参数模式加载 |\n| 输入 | `AIC-2026-53177580-算法代码/e235_warm_expert/e235_model.joblib` | E235 最终已训练对象，必要父对象随相同子包保留 |')
s=s.replace('本材料用随包代码与权重（或从零重训出的组件）能在离线环境重建出与提交完全相同的 `result.csv`', '本材料用随包代码与权重，或按所述冷训练/暖启动 refit 重新生成的组件，在离线环境重建提交 `result.csv`')
R.write_text(s,encoding='utf-8',newline='\n')
audit={'docx_sha256':hashlib.sha256(D.read_bytes()).hexdigest(),'readme_sha256':hashlib.sha256(R.read_bytes()).hexdigest(), 'body_han_chars_excluding_title_cover':len(re.findall(r'[\u4e00-\u9fff]',body)), 'overview_han_chars':len(re.findall(r'[\u4e00-\u9fff]',overview)), 'seven_chapters_exact':len([p for p in doc.paragraphs if p.style.name=='Heading 1'])==7,'confirmed_team':'张一涵 队长; 刘凤琴 队员; 杜亿伟 队员; no individual assignments','no_individual_work_attribution':True,'new_weights_execution_validation':'await root executed proof; no claim of completed weights inference added'}
(WORK/'report_content_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(audit,ensure_ascii=False,indent=2))
