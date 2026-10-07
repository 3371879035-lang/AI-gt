from pathlib import Path
from docx import Document
import re,json,hashlib
root=Path(r'D:\AI+钢铁5\双份模型补齐_20261007_2000')
work=root/'report_work'
stage=root/'staging/AIC-2026-53177580-求放过-复赛-张一涵'
docx=stage/'AIC-2026-53177580-技术方案.docx'
mdfile=stage/'AIC-2026-53177580-README.md'
doc=Document(docx)
changes={
11:'最终部署铁列由E235链路的原规范父模型参数重新推理，其中V20Y对象位于“AIC-2026-53177580-算法代码/e235_warm_expert/t2/models/v20y.joblib”，必要父对象和预处理参数同时保留。另保留“模型文件与运行环境/iron/pipeline.joblib”及TRAIN.json，供独立冷训练和数值复核；源码为iron_pipeline。两条参数路线使用同类模型但对象不同，本次实测21行相差最多约3×10⁻¹⁰，不能把数值接近写成逐字节相同。weights最终输出保留原规范父模型推理列，独立对象只作不超过10⁻⁸的交叉核对，不读取冻结铁列，也不逐行修正预测。冷训练只用官方训练两表，记录配置与训练输入哈希；最终CSV再按十位小数验证。',
7:doc.paragraphs[7].text.replace('运行时用--data-dir指定四表目录。','训练时用--data-dir指定四表目录；weights参数推理只需两张测试特征表。'),
22:doc.paragraphs[22].text.replace('默认--mode weights直接加载Iron、E235和181个时长专家的已训练参数，以官方测试特征重新推理；','默认--mode weights从E235链路原父模型参数生成规范铁列，同时加载E235和181个时长专家参数，以官方测试特征重新推理；独立Iron对象加载后仅作数值复核；'),
23:doc.paragraphs[23].text.replace('新增的181份参数推理路径以同一成员清单、同一测试样本顺序和原提交CSV哈希作为验收条件。','本次新增181份时长专家参数已按冻结配方真实冷训练导出，721.36秒完成181个成员；成员预测与原数组逐位一致，每份参数冷加载检查也全部通过。整链参数推理仍以同一测试样本顺序和原提交CSV哈希作为验收条件，最终部署使用原规范父模型铁列。')
}
for i,text in changes.items():
    doc.paragraphs[i].clear();doc.paragraphs[i].add_run(text)
doc.save(docx)
md=mdfile.read_text(encoding='utf-8')
replacements={
'# 期望：铁列与 AIC-2026-53177580-模型文件与运行环境/inputs/e235_iron.txt 最大差 = 0':'# 期望：与参考铁列数值差不超过 1e-8；独立对象不替换规范部署父模型的最终铁列',
'| 输入 | `AIC-2026-53177580-模型文件与运行环境/iron/pipeline.joblib` | 铁次模型 |':'| 输入（数值复核） | `AIC-2026-53177580-模型文件与运行环境/iron/pipeline.joblib` | 独立 Iron 冷训练对象；参数模式加载后作不超过1e-8的交叉核对，不替换最终规范铁列 |\n| 输入（规范铁列） | `AIC-2026-53177580-算法代码/e235_warm_expert/t2/models/v20y.joblib` 及同包必要父对象 | 原部署链路的 Iron 参数推理对象；最终铁列由该参数链路重新推理 |',
'默认模式为 `weights`，使用 Iron、E235 与 181 个时长专家的真实已训练参数重新推理。':'默认模式为 `weights`，使用原部署 E235/T2 父模型链路生成规范铁列，并用 E235 与181个时长专家的真实已训练参数重新推理；独立 Iron 对象只作数值交叉核对。',
'| `weights`（默认） | 加载 `iron/pipeline.joblib` 推理 |':'| `weights`（默认） | 原 E235/T2 父参数链路推理规范铁列；`iron/pipeline.joblib` 仅作数值复核 |',
'| Iron | `模型文件与运行环境/iron/pipeline.joblib`；`算法代码/iron_pipeline/run.py predict` |':'| Iron | 原 `算法代码/e235_warm_expert/t2/models/v20y.joblib` 与必要父对象通过E235入口推理最终规范铁列；独立 `模型文件与运行环境/iron/pipeline.joblib` 加载作数值复核 |',
'已训练的 Iron 模型；包含拟合后的管线对象。`iron_pipeline/run.py predict` 加载本文件推理。':'已训练的独立 Iron 管线对象，用于冷训练复现与数值复核；`iron_pipeline/run.py predict` 加载。本次与规范父对象有21行最高约3e-10差异，不能替换最终规范铁列。',
'T2 父模型参数及拟合后的预处理/教师对象，是 E235 推理所需的前置。':'T2 父模型参数及拟合后的预处理/教师对象，是 E235 推理所需的前置；其中原V20Y参数链路生成最终规范铁列。'
}
for old,new in replacements.items():
    assert old in md, old
    md=md.replace(old,new)
needle='### 7.4 学得参数、固定配方与预测缓存的区别\n\n'
md=md.replace(needle,needle+'最终铁列采用原 E235/T2 规范父参数链路的现场推理输出。独立 `iron/pipeline.joblib` 也真实加载推理，但本次与原父对象有21行最多约3e-10的浮点差异；它只作差值不超过1e-8的数值复核，不代替规范部署列，不读取冻结铁列补答案，也不逐行硬编码修正。\n\n')
mdfile.write_text(md,encoding='utf-8')
han=lambda s:len(re.findall(r'[\u4e00-\u9fff]',s))
body=''.join(p.text for p in doc.paragraphs[3:])+''.join(c.text for t in doc.tables for row in t.rows for c in row.cells)
auditfile=work/'report_content_audit.json'
audit=json.loads(auditfile.read_text(encoding='utf-8'))
audit.update(docx_sha256=hashlib.sha256(docx.read_bytes()).hexdigest(),readme_sha256=hashlib.sha256(mdfile.read_bytes()).hexdigest(),body_han_chars_excluding_title_cover=han(body),overview_han_chars=han(doc.paragraphs[4].text),canonical_iron_parameter_route='E235/T2 original parent parameters; standalone pipeline only 1e-8 numerical crosscheck',standalone_iron_observed_difference={'rows':21,'max_abs_delta_approx':3e-10},new_weights_execution_validation='181 cold export721.36sec and coldload passed; awaiting root canonical Iron corrected end-to-end exact CSV proof')
auditfile.write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(audit,ensure_ascii=False))
