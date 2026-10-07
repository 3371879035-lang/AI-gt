from pathlib import Path
import json, re
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(r'D:\AI+钢铁5\按官方模板调整_20261007_192219')
WORK = ROOT / 'report_work'
PACKAGE = ROOT / 'staging/AIC-2026-53177580-求放过-复赛-张一涵'
OUT = PACKAGE / 'AIC-2026-53177580-技术方案.docx'
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.top_margin, sec.bottom_margin = Cm(2.0), Cm(2.0)
sec.left_margin, sec.right_margin = Cm(2.4), Cm(2.4)
sec.header_distance, sec.footer_distance = Cm(0.8), Cm(0.8)
for name in ['Normal', 'Title', 'Heading 1', 'Heading 2']:
    s = doc.styles[name]
    s.font.name = 'Times New Roman'
    s._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'), '宋体')
    s.font.color.rgb = RGBColor(0, 0, 0)
    s.paragraph_format.space_after = Pt(5)
    s.paragraph_format.line_spacing = 1.15
doc.styles['Normal'].font.size = Pt(10.5)
doc.styles['Normal'].paragraph_format.first_line_indent = Pt(21)
doc.styles['Normal'].paragraph_format.widow_control = True
doc.styles['Title'].font.size = Pt(18)
doc.styles['Title'].font.bold = True
# The bundled default Title style has a blue paragraph border; remove it.
for style in doc.styles:
    for border in list(style._element.iter(qn('w:pBdr'))):
        border.getparent().remove(border)
for name, size in [('Heading 1', 13), ('Heading 2', 11)]:
    s=doc.styles[name]; s.font.size=Pt(size); s.font.bold=True
    s.paragraph_format.space_before=Pt(10)
    s.paragraph_format.space_after=Pt(6)
    s.paragraph_format.first_line_indent=Pt(0)
    s.paragraph_format.keep_with_next=True

hp=sec.header.paragraphs[0]
hp.text='2026 第八届全球校园人工智能算法精英大赛'
hp.alignment=WD_ALIGN_PARAGRAPH.RIGHT
hp.paragraph_format.first_line_indent=Pt(0)
for r in hp.runs: r.font.size=Pt(8)
fp=sec.footer.paragraphs[0]
fp.alignment=WD_ALIGN_PARAGRAPH.CENTER
fp.paragraph_format.first_line_indent=Pt(0)
fld=OxmlElement('w:fldSimple'); fld.set(qn('w:instr'),'PAGE'); fp._p.append(fld)

def p(text, style=None):
    v=doc.add_paragraph(text, style)
    if style: v.paragraph_format.first_line_indent=Pt(0)
    return v

def h(text, level=1): return p(text,'Heading '+str(level))

def table(headers, rows, widths, size=9):
    t=doc.add_table(rows=1, cols=len(headers))
    t.alignment=WD_TABLE_ALIGNMENT.CENTER; t.autofit=False
    for i,w in enumerate(widths): t.columns[i].width=Cm(w)
    for i,v in enumerate(headers): t.rows[0].cells[i].text=v
    for values in rows:
        cells=t.add_row().cells
        for i,v in enumerate(values): cells[i].text=str(v)
    for ri,row in enumerate(t.rows):
        trpr=row._tr.get_or_add_trPr()
        cant=OxmlElement('w:cantSplit'); trpr.append(cant)
        if ri==0:
            repeat=OxmlElement('w:tblHeader'); trpr.append(repeat)
        for ci,c in enumerate(row.cells):
            c.width=Cm(widths[ci]); c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            tcp=c._tc.get_or_add_tcPr()
            margins=OxmlElement('w:tcMar')
            for edge,value in [('top','75'),('left','85'),('bottom','75'),('right','85')]:
                el=OxmlElement('w:'+edge); el.set(qn('w:w'),value); el.set(qn('w:type'),'dxa'); margins.append(el)
            tcp.append(margins)
            bd=OxmlElement('w:tcBorders')
            for edge in ['top','left','bottom','right']:
                el=OxmlElement('w:'+edge); el.set(qn('w:val'),'single'); el.set(qn('w:sz'),'4'); el.set(qn('w:color'),'D9D9D9'); bd.append(el)
            tcp.append(bd)
            if ri==0:
                sh=OxmlElement('w:shd'); sh.set(qn('w:fill'),'EEEEEE'); tcp.append(sh)
            for para in c.paragraphs:
                para.paragraph_format.first_line_indent=Pt(0)
                para.paragraph_format.line_spacing=1.05
                para.paragraph_format.space_after=Pt(1)
                for run in para.runs:
                    run.font.size=Pt(size)
                    run.font.bold=(ri==0)
    p('')
    return t

title=p('高炉铁次预测复赛技术方案','Title')
title.alignment=WD_ALIGN_PARAGRAPH.CENTER
v=p('参赛编号 AIC-2026-53177580    团队 求放过    队长 张一涵')
v.alignment=WD_ALIGN_PARAGRAPH.CENTER; v.paragraph_format.first_line_indent=Pt(0)
v=p('赛题 4177 高炉铁次预测    复赛第二轮    材料更新 2026年10月7日')
v.alignment=WD_ALIGN_PARAGRAPH.CENTER; v.paragraph_format.first_line_indent=Pt(0)

h('一、算法概述')
overview='本作品面向高炉铁次预测，在官方复赛数据给出的工况条件下，同时估计铁水重量与出铁时长，为出铁计划和生产调度提供数值依据。方案把两个目标拆为独立管线：铁水重量沿用冻结的V20Y集成模型，结合梯度提升树、袋装和方向外推；时长由181个本队自训练神经专家逐样本取中位数，再与E235暖专家融合并进行固定水平对齐。E235以本队已训练参数初始化，采用参数邻域扰动优化，固定进行十一轮再训练。专家配置、输入顺序、融合规则和输出精度均随材料冻结，避免运行时依赖变化的候选池。本队对应提交的排行榜最高分为96.5146。交付同时提供已训练参数和可复现训练脚本，评审可直接加载模型推理，也可用官方数据重训铁侧、时长专家及E235后组装结果。独立的新环境复现已验证322条预测与提交原件逐字节一致。该成果的应用价值在于形成一条可离线运行、可追溯并可验证的预测流程；实际生产部署仍需另行验证数据分布和运行条件。'
p(overview)

h('二、实现方案')
h('2.1 任务与数据处理',2)
p('复赛第二轮官方训练集有2754条样本，测试集有322条样本。模型读取train_samples.csv、train_features.csv、test_samples.csv和test_features.csv四表，通过sample_id对齐样本。训练标签为tap_iron和tap_time_len，分别表示铁水重量和出铁时长；spout_no表示铁口编号。训练样本的铁水重量约为293.9至927.9吨，出铁时长约为62.0至223.5分钟。测试表不提供真实标签，程序只据特征生成两列预测。原始官方数据由组委会提供，材料中保留相对路径入口，运行时用--data-dir指定四表目录。')
p('数据预处理、特征选择和模型拟合使用训练数据；训练与测试数据的入口分离。模型只接受赛题允许的输入，没有引入外部训练数据、外部预训练模型或在线模型服务。铁侧、时长侧分别保存预处理规则与样本顺序。缺失值处理和特征变换在训练阶段建立，再以同一对象应用到测试特征，避免训练与推理采用不同口径。交付代码保留数据边界、来源清单和哈希记录；中间训练前置可展开审查，其预测缓存和模型参数有明确用途区分。')
h('2.2 铁水重量模型',2)
p('铁侧采用V20Y集成管线。基础CatBoost回归器使用MAE损失，深度为3，迭代700轮，学习率0.035，L2正则为10；三个固定种子42、137和271用于降低初始化与采样带来的波动。组合层保留历史父模型方向，iron_extrapolation固定为2.5，并采用32个袋装成员、0.8采样比例和种子891。袋级输出按0.06与0.94分位数截尾，减少少数极端预测对组合结果的影响。配置随TRAIN.json冻结，不在测试推理时重新选择。')
p('已训练模型位于“AIC-2026-53177580-模型文件与运行环境/iron/pipeline.joblib”，同目录TRAIN.json记录配置与训练输入哈希。训练和推理源码位于算法代码目录的iron_pipeline。铁侧既可直接加载参数，也可只读取官方训练两表重新冷训练。冷训练记录明确注明不读取测试数据和参考预测列；重建预测需与提交铁列校验。最终输出按十位小数格式化，从而把数值计算一致性落实到CSV文本一致性。')
h('2.3 时长神经专家与中位数聚合',2)
p('时长侧保留181个明确列入清单的神经专家，包括141个历史配置与种子成员，以及40个独立种子成员。基础配方为分布神经网络，使用加性骨干与乘积交互，宽度16、深度2，学习率0.001、权重衰减0.003、批大小256；分位数辅助任务采用0.1、0.5和0.9。输入选取压差、炉喉温度、热风温度、煤比、焦比和铁口等十个工况特征，并包含煤比与质量、下部压差与焦比、上部压差与焦比三对乘积。')
p('181个成员并非全部使用完全相同配置。train_time_expert.py按cfgpool、xpool和poolT家族读取冻结的变体与种子，配方差异包括容量、正则、训练预算、辅助分位数、输入扰动或平均参数。训练过程按既定内部分折和早停规则确定轮数；重训时保持原规则。retrain_all_experts.py负责按清单并行重训，输出各成员的测试预测以及独立日志。并行只改变执行顺序，不改变种子、数据行序或聚合成员。')
p('每条测试样本取181个专家预测的中位数。中位数能减弱少数成员的异常输出，但不能据此宣称预测区间已经校准。模型目录time下的.npz与.npy为冻结预测缓存，用于快速组装及重训验收，它们不是神经网络参数。材料交付这些成员的可复现训练脚本、配置和种子，评审可用官方数据重新训练后逐成员比对，不必把缓存当作训练结果的唯一证据。')
h('2.4 E235暖专家训练与融合',2)
p('E235采用本队已训练的13个专家作为初始化，保留其结构与预处理对象，使用SAM参数邻域扰动训练。每次更新先测量当前参数的目标，再在半径0.05的邻域中计算扰动目标，恢复基础参数后更新，以控制局部参数扰动对预测的影响。最终部署固定在2754条官方训练样本上再训练11轮；FULL_REFIT.json保留第零轮至第十一轮曲线，训练误差与验证误差分开记录。测试特征不传入该拟合步骤，测试标签和官方分数不用于训练或校准。')
p('E235最终参数位于算法代码目录的e235_warm_expert/e235_model.joblib；相同目录还包含推理所需的本队专家参数、父模型和预处理对象。可复现训练入口为e235_warm_expert_train/research/export_requested_e235.py的train子命令，训练前置包含源码快照、作业配置、初始化权重及行外教师来源信息。这里的训练是从随包初始化进行暖启动再训练，不能解释为把所有祖先模型重新随机初始化。交付同时提供最终已训练参数和该再训练脚本。')
p('设E235时间列为e，181专家中位数为m，先将m的均值对齐到e，再按0.70与0.30加权。融合结果整体平移到冻结水平126.24783052173914分钟，并保留十位小数。水平常量及锚点来源随材料保留，不使用测试真实时长；运行时不改变该常量或逐样本手工修正。最终结果名为E235xmed18130，对应本队当前冻结的最高分提交。该固定组合的效果以提交回执和独立复现为依据，不把本地分数直接等同于官方分数。')
h('2.5 验证与交付流程',2)
p('开发阶段使用训练集内部dev0、dev1和dev2三个历史分折，并与同一折、同一数据范围的冻结父模型做配对比较。E235留存记录中的分数增量分别为0.001803、0.000364和0.004460；这些数值是本地开发证据，分折反复使用，不能当作独立盲测或当前排行榜成绩。选定配置后，最终训练固定轮数和输入，所有未知测试标签保持不可见。复现验收另外检查模型加载、导出配方、成员顺序和完整结果哈希。')
p('交付提供两条运行路径。冻结路径加载Iron与E235的已训练参数，读取时长成员缓存并组装结果；完整路径重新冷训练Iron、重训181个专家，并从本队初始化暖启动再训练E235，最后用新生成预测组装CSV。端到端入口为算法代码目录的reproduce_end_to_end.py，运行模式为--mode frozen或--mode full。前者适合快速复核，后者核验训练代码；具体安装命令和参数见根目录README。')
p('2026年10月7日的独立复现使用全新Python环境、全新解压目录和新的输出目录。完整训练路径运行完成，铁列、E235列及181个成员预测均通过对应检查，最终CSV与原提交逐字节相同；工程测试为13项通过、2项跳过。运行成本取决于CPU和并行度，加载推理为秒级，完整训练约九分钟，该时间只说明本次环境，不承诺其他机器相同耗时。')
p('结果文档目录包含result.csv和求放过_bf_tap_predict_round2.zip。CSV严格使用sample_id、pred_tap_iron、pred_tap_time_len三列，共322条记录，编号与官方测试样本逐行对应，预测值全部有限且为正。评分结果ZIP只包含result.csv；作品材料文件夹则另含代码、模型、训练脚本与技术报告，两者用途分开。最终CSV的SHA-256为bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28，结果ZIP的SHA-256为a0ce055e2491d85ee1b7bc9029e36401bda9f284b4ee566b9a651da2c1deca1c。')

h('三、算法创新点')
p('本队的主要贡献是针对赛题建立可核验的组合机制，而非提出全新的通用算法。第一，两个目标分别建模，固定铁侧的成熟管线，围绕时长开展独立专家训练，减少一侧探索对另一侧的连带扰动。袋装树模型保留铁水重量方向，神经专家利用加性表示和少量交互刻画时长变化，两类结构按目标职责组合。')
p('第二，时长采用固定成员中位数与E235暖专家融合。专家池降低个别成员输出对结果的影响，暖专家再训练则在已学表示的基础上进行参数邻域优化。平均水平对齐把成员之间的整体偏移和样本间变化分开处理；冻结融合权重、水平锚点与种子，使效果能够由相同输入重建。该机制的贡献需由同条件对照判断，不能将成员多、网络深或训练误差低直接称为创新有效。')
p('第三，把模型交付与实验可追溯性合并设计。每条管线都有已训练对象或完整训练入口；专家预测缓存明确标识，输入与参数通过清单和哈希对应；独立环境重新训练后再组装提交文件。通过这种交付方式，评审可以检查单列、单成员和最终CSV，避免只能复现某个不断增长的研究缓存。')

h('四、问题与思考')
p('开发中的首要困难是小样本下训练提升与泛化提升并不一致。历史Attention实验中，较深网络训练分曾达到99.06，而验证分约94.90，说明容量增加能拟合训练细节，却未形成相应验证收益。我们据此保留低容量表示、正则和内部分折选择，最终采用专家组合与有界训练预算，而不是通过扩大预测波动或挑选训练最好的一轮来追求成绩。Attention仍可作为后续研究线，但必须有匹配父版本的外层证据。')
p('第二个问题是极小本地增量不稳定。历史小权重融合曾在开发分折得到微小正值，提交后并未超过冻结父结果；重复查看同一分折也会使选择偏向偶然有利样本。因此本报告把训练分、本地开发分、复现一致性和官方回执分别记录。三折全正是一个观察，不能保证迁移；新增模型必须先与本地相同历史版本比较，不能把官方分数与不同分折分数相减作为训练反馈。')
p('第三个问题是候选池变化导致输入漂移。若实验脚本直接读取持续增长的共享pool，历史结果依赖当时的成员集合，后来重跑就可能改变。本次最终方案锁定181成员清单、配置、种子、预测文件和源代码范围，完整复现不访问旧研究目录。输出目录独立，已有结果不被训练进程覆盖；最终CSV用固定顺序和文本精度保存，避免同一预测因导出方式不同而改变。')
p('第四个问题是暖启动训练的解释和交付边界。E235依赖本队训练的初始化专家与教师对象，只提供最终joblib或只提供训练入口都会让来源不完整。材料同时提交这些参数、清单、源码和训练前置，并注明11轮再训练路径。缓存只承担快速组装和验收作用；加载参数推理、从参数暖启动重训、从随机初始化重训是不同能力，报告按实际完成范围描述。')
p('后续若进入新的数据阶段，我们将先诊断工况分布偏移，在新的受控分折上重新评估固定融合权重和水平对齐。模型级的异构组合、合法事件顺序表示和任务约束的预测编码可继续研究，但应与普通低容量残差网络做同条件消融，检验收益是否来自新机制。Dream-RSI和RRSI用于研究策略回放与迭代管理时，也需要真实已完成历史、不可变输入和失败记录，不能模拟未知得分或将预设参数轮换等同于自主研究。本次提交只交付已经冻结并复现的预测方案。')

h('五、过程进度')
p('以下按留存作业记录和交付活动列出可核验阶段。早期探索未据零散文件时间外推项目启动日期；同日的不同任务可以交叉进行。表中日期均采用北京时间。')
table(['阶段','开始时间','结束时间','主要完成内容'],[
['数据与部署输入核对','2026-10-02','2026-10-02','核对官方四表、样本顺序及E235训练输入边界，固定训练前置。'],
['模型训练与本地验证','2026-10-02 04:14','2026-10-02 04:18','完成E235三个开发折作业，记录同父版本增量和训练设置。'],
['最终模型与配方冻结','2026-10-02','2026-10-02 23:40','固定E235部署对象与组合规则，保存部署冻结记录。'],
['技术报告与交付整理','2026-10-05','2026-10-07','整理算法、参数和训练脚本，按官方七章模板调整报告及材料目录。'],
['独立复现与提交复核','2026-10-07','2026-10-07','在新环境执行完整训练和推理、工程测试及CSV哈希验收；核对提交材料。'],
], [3.15,3.15,3.15,6.75],size=8.5)

h('六、团队信息')
team=[{'姓名':'张一涵','角色':'队长'}, {'姓名':'刘凤琴','角色':'队员'}, {'姓名':'杜亿伟','角色':'队员'}]
p('参赛团队成员为张一涵（队长）、刘凤琴（队员）和杜亿伟（队员）。')

h('七、解题参考')
p('赛题资源包括组委会公布的“高炉铁次预测”赛题规则、复赛四表数据及数据字段说明，官方复赛作品提交要求，以及“算法赛题技术方案大纲”参考模板。赛题规则地址为https://www.aicomp.cn/tracks/tracks-6/4177.html，提交材料结构和本报告七章组织以组委会要求为依据。')
p('实现使用CatBoost、PyTorch、NumPy、pandas、scikit-learn和joblib等开源软件。版本由随包requirements.txt固定，模型训练与推理对应的软件说明可参阅CatBoost官方Python接口文档和PyTorch官方文档。全部模型参数由本队训练，不将开源软件依赖视作外部预训练权重。')
p('复现依据为随包recipe.json、TRAIN.json、E235的FULL_REFIT.json与DEPLOYMENT_FREEZE.json、三个开发折作业结果以及成员清单。对最终结果的核验使用数据边界记录、参数和输出哈希、完整重训日志与工程测试。README另列安装和运行命令，评审可沿目录定位到最终参数与各训练入口。')

doc.save(OUT)
body='\n'.join(x.text for x in doc.paragraphs if x.style.name not in ('Title',))+'\n'+'\n'.join(c.text for t in doc.tables for row in t.rows for c in row.cells)
audit={'docx':str(OUT),'overview_han_chars':len(re.findall(r'[\u4e00-\u9fff]',overview)),'overview_nonspace_chars':len(re.sub(r'\s','',overview)), 'body_han_chars':len(re.findall(r'[\u4e00-\u9fff]',body)),'chapters':[x.text for x in doc.paragraphs if x.style.name=='Heading 1'],'team_confirmed':True,'team':team,'source_date_records':['E235 job created_at 2026-10-01T20:14:11Z converted to Asia/Shanghai','E235 result finished_at 2026-10-01T20:17:47Z..20:18:21Z','DEPLOYMENT_FREEZE freeze_time_utc 2026-10-02T15:40:17Z','original report date 2026-10-05','new full isolated audit 2026-10-07']}
(WORK/'report_content_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(audit,ensure_ascii=False,indent=2))
