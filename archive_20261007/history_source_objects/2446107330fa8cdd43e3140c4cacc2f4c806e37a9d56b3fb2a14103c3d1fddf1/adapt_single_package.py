from pathlib import Path
from docx import Document
import json,hashlib,re
R=Path(r'D:\AI+钢铁5\单包分类交付_20261007_203744')
W=R/'report_work';W.mkdir(parents=True,exist_ok=True)
P=R/'staging/AIC-2026-53177580-求放过-复赛-张一涵'
OLD=Path(r'D:\AI+钢铁5\双份模型补齐_20261007_2000')
MD=P/'AIC-2026-53177580-README.md'
md=MD.read_text(encoding='utf-8')
start=md.index('## 一、目录结构')
end=md.index('## 二、运行环境与依赖安装')
intro='''## 一、主包结构与首次合并解压

只提交一个完整主ZIP：`AIC-2026-53177580-求放过-复赛-作品材料.zip`。主包解压后的队伍根目录包含下面6个文件；代码和参数分别装在同层的两个内部分类ZIP中。技术报告仅交付PDF，不含Word或LaTeX源文件。

```
AIC-2026-53177580-求放过-复赛-张一涵/
├─ AIC-2026-53177580-README.md
├─ AIC-2026-53177580-技术方案.pdf
├─ AIC-2026-53177580-训练好的模型参数文件.zip
├─ AIC-2026-53177580-可复现训练脚本及推理代码.zip
└─ AIC-2026-53177580-赛题结果文档/
    ├─ 求放过_bf_tap_predict_round2.zip（原评分结果ZIP，仅含result.csv）
    └─ result.csv（同一最高分结果）
```

**运行任何安装、训练或推理命令之前，先把两个内部分类ZIP合并解压。**两ZIP内部均已带同名队伍根目录，因此从外层队伍根目录执行时，解压目标必须是该目录的上级，不能写成当前目录，否则会出现“队伍目录/队伍目录”两层嵌套。

PowerShell进入外层主包解压得到的队伍目录，再调用Python标准库解压，无需额外解压软件：

```powershell
Set-Location -LiteralPath '<主ZIP解压后的队伍目录>'
python -X utf8 -c "from pathlib import Path;from zipfile import ZipFile;r=Path.cwd();names=['AIC-2026-53177580-训练好的模型参数文件.zip','AIC-2026-53177580-可复现训练脚本及推理代码.zip'];[(ZipFile(r/n).extractall(r.parent)) for n in names];assert (r/'AIC-2026-53177580-算法代码/reproduce_end_to_end.py').is_file();assert (r/'AIC-2026-53177580-模型文件与运行环境/time/weights/MODEL_MANIFEST.json').is_file();print('MERGED_OK:',r)"
```

以上只展开内部ZIP，不修改它们或结果文件；解压后仍在同一个外层队伍根目录。也可把两个内部ZIP一起解压到同一独立工作目录，然后进入其中生成的队伍根目录运行；这种方式还应从外层复制“赛题结果文档”目录，以便进行原提交结果对照。后文的所有相对路径和命令均以**已经完成合并解压的队伍根目录**为工作目录。每个独立示例都应从此目录重新开始，不继承前一个示例的 `cd` 状态。

合并后增加的主要目录如下，模型技术和原有相对路径不变：

```
AIC-2026-53177580-算法代码/
├─ iron_pipeline/                 独立Iron冷训练、推理和数值复核
├─ time_pipeline/重训专家/        181专家的训练、参数导出和参数加载推理
├─ e235_warm_expert/              E235最终对象、原父模型参数与规范推理入口
├─ e235_warm_expert_train/        E235训练源码、自有初始化及训练前置
├─ reproduce_end_to_end.py        weights/frozen/full整链入口
└─ validate/                     格式、结果和复现校验
AIC-2026-53177580-模型文件与运行环境/
├─ AIC-2026-53177580-requirements.txt
├─ iron/pipeline.joblib、TRAIN.json
├─ time/weights/*.pt、time/weights/MODEL_MANIFEST.json
├─ time/experts_full_time.npz、time/poolT/*.npy、time/e235_time_package_result.csv
└─ inputs/sample_ids.json、inputs/e235_iron.txt及来源锚点
```

参数文件和训练脚本在两个内部ZIP中分开分类，合并后按原路径加载。E235参数也分布在“算法代码”目录的子包内，不能仅凭解压后的上级目录判断文件类型；逐组件分类见第七节。

'''
md=md[:start]+intro+md[end:]
old='''技术报告 PDF 使用 XeLaTeX 编译，独立 `.tex` 源文件随包。模型训练与推理不需要 LaTeX；如需重新生成报告，另用含中文支持的 TeX Live/XeLaTeX，在作品根目录运行下列命令（先创建并指定独立报告构建目录，不把辅助文件混入提交材料）：

```bash
xelatex -interaction=nonstopmode -halt-on-error -output-directory <报告构建目录> AIC-2026-53177580-技术方案.tex
```'''
assert old in md
md=md.replace(old,'技术报告PDF由XeLaTeX编译生成，本次主包仅提交PDF。Word、LaTeX源文件和编译辅助文件留在交付包外的审计记录中；模型训练、参数推理与复现不需要安装Word或LaTeX。')
md=md.replace('- 安装依赖：','- 完成第一节的两个内部ZIP合并解压后安装依赖：')
md=md.replace('实际模型复现优先运行第六节的 `weights` 入口；','先完成第一节的合并解压，再执行本节命令。实际模型复现优先运行第六节的 `weights` 入口；')
md=md.replace('以下路径均相对于作品根目录。','以下路径均相对于完成两个内部ZIP合并解压后的作品根目录。')
md=md.replace('以下命令从作品根目录运行：','以下命令从第一节完成合并解压后的作品根目录运行：')
start=md.index('## 八、两个辅助分类分包')
md=md[:start]+'''## 八、主包内的两个分类ZIP

本次只上传一个完整的 `AIC-2026-53177580-求放过-复赛-作品材料.zip`。两个分类ZIP已经放在该主包的队伍根目录同一层，是主包内部的参数与源码材料，不需要分别上传，也没有包外辅助ZIP依赖。

| 内部分类ZIP | 内容与边界 |
|---|---|
| `AIC-2026-53177580-训练好的模型参数文件.zip` | 原48个 `.pt` / `.joblib` 参数或拟合对象，加新增181个时长专家 `.pt`，合计229个；包括最终部署参数、必要本队初始化和预处理/父对象，另附必要加载JSON清单。229不是229个独立最终预测模型；预测缓存不归类为参数。 |
| `AIC-2026-53177580-可复现训练脚本及推理代码.zip` | 算法源码、训练及推理入口、requirements、配置，以及明确标为预测缓存的 `.npy` / `.npz` 等辅助文件；不包含 `.pt` / `.joblib`。 |

两个内部ZIP均保留原队伍根名称与文件相对路径，二者合并后恢复完整“算法代码”和“模型文件与运行环境”目录树；根README、技术报告PDF及“赛题结果文档”由外层主包提供。只解压其中一个不足以完成参数推理或暖启动训练。具体合并命令见第一节；从外层队伍根执行时，请解压到其上级而不是当前目录，避免重复队伍目录。

主包不含技术报告Word或TeX源文件，只有PDF；两个内部分类ZIP、结果CSV与原结果ZIP保持原字节不变。模型参数、训练代码及结果之间的可复现关系保持不变。
'''
MD.write_text(md,encoding='utf-8')
doc=Document(OLD/'staging/AIC-2026-53177580-求放过-复赛-张一涵/AIC-2026-53177580-技术方案.docx')
p=doc.paragraphs[22]
text=p.text
marker=' 为便于分类交付，'
assert marker in text
text=text[:text.index(marker)]+' 本次只提交一个完整作品材料ZIP，队伍根目录同层放置训练好的模型参数ZIP和可复现训练脚本及推理代码ZIP，另有README、技术报告PDF及结果目录内两份原结果文件。报告仅交付PDF，不提交Word或TeX源码。两个内部ZIP均带队伍根名称，应合并解压到外层队伍目录的上级，再按原相对路径运行，避免重复队伍目录。参数、源码和预测缓存按类别说明，两内部ZIP及原结果均保持原字节。'
p.clear();p.add_run(text)
p=doc.paragraphs[24]
text=p.text.replace('作品材料文件夹则另含代码、模型、训练脚本与技术报告，两者用途分开。','完整作品材料ZIP包含内部参数ZIP、脚本ZIP、README、PDF及结果目录，合并两内部ZIP后展开代码、模型和训练脚本；评分结果ZIP与作品材料ZIP用途分开。')
p.clear();p.add_run(text)
p=doc.paragraphs[43]
text=p.text.replace('README另列安装和运行命令，','README先列两内部ZIP的合并解压步骤，再列安装和运行命令，')
p.clear();p.add_run(text)
docx=W/'report_authoring.docx';doc.save(docx)
han=lambda s:len(re.findall(r'[\u4e00-\u9fff]',s))
body=''.join(p.text for p in doc.paragraphs[3:])+''.join(c.text for t in doc.tables for r in t.rows for c in r.cells)
audit=json.loads((OLD/'report_work/report_content_audit.json').read_text(encoding='utf-8'))
audit.update(docx_sha256=hashlib.sha256(docx.read_bytes()).hexdigest(),readme_sha256=hashlib.sha256(MD.read_bytes()).hexdigest(),body_han_chars_excluding_title_cover=han(body),overview_han_chars=han(doc.paragraphs[4].text),submission_report_formats='PDF only; DOCX and TEX audit-only',packaging='one outer ZIP; inner model and source ZIPs at same team-root layer; merge extract to parent',inner_zip_bytes_untouched=True)
(W/'report_content_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
builder=(OLD/'report_work/build_latex_report.py').read_text(encoding='utf-8')
builder=builder.replace("ROOT=Path(r'D:\\AI+钢铁5\\双份模型补齐_20261007_2000')", "ROOT=Path(r'D:\\AI+钢铁5\\单包分类交付_20261007_203744')")
builder=builder.replace("DOCX=PACKAGE/'AIC-2026-53177580-技术方案.docx'", "DOCX=WORK/'report_authoring.docx'")
builder=builder.replace("TEX=PACKAGE/'AIC-2026-53177580-技术方案.tex'", "TEX=WORK/'AIC-2026-53177580-技术方案.tex'")
builder=builder.replace('% Exact text transcribed from the submitted DOCX; Word file is left unchanged.', '% Authoring source is retained only in audit workspace; submitted report is PDF only.')
(W/'build_latex_report.py').write_text(builder,encoding='utf-8')
print(json.dumps(audit,ensure_ascii=False))
