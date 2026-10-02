"""Keep only the latest reviewed stage and pending substantive next mechanism."""
from common import ROOT,read,write
current=read(ROOT/'CURRENT_PHASE.json')
if current['phase']!='group_risk_origin_v40' or current['root_reviewed_unique_jobs']!=2383 or not current['audit_completed']:
    raise ValueError('Root group-risk closure required')
current['next_mechanism_status']='Eight numerical prerequisites and actual own-FIT matrix schema reviewed; no full model, independent freeze or training yet'
write(ROOT/'CURRENT_PHASE.json',current)
prefix=('最新root闭环：group_risk_origin_v40正常完成36inner+32uniqueblind、0fail，driver44368正常结束不重启。'
    'independent audit38196 created1790938577.928646已在自己main任何审计工作前保存真实identity/source，正常完成68artifact/hash/保存推理/双metric/'
    'selectedFIT groupstate及训练前固定9inner全轨迹/events/tensors/adversary/prediction exact；不是所有NN重建。'
    'root亲读36inner全部指标、18new完整checkpoint曲线、全部18newouter双metric/同foldactualstrong父子和三实际replay，'
    'ROOT_CURVE_INTERPRETATION/reviewed_jobs/registry完成，总2383actualuniquejob含controls/refits不是2383算法。'
    '18actualV12普通inner/outer pred/ID/step/fullCURVES以及森林/T2盲PRE_METRIC_GATE先truth。\n\n'
    'V40 winner对strong[-.00280065076434,-.0108195751135,0]mean-.00454007529262，不推广不出ZIP。'
    '六dev2new全选0，dev0全8，dev1选4/8/16；实际q最高约.558/.536/.521、函数/新state确实运动，非inactive/实现错误。'
    'adaptive/equal/普通配对有小量混合收益，但所有非零newouter都负强父；第三折0为初始T2继承。'
    'static/learned12arm三个terminal相同，不宣传policy收益；不扫eta/seed/epoch/width/层数挽救失败。\n\n'
    '最新FACTOR_ADAPTATION_ORIGIN_PROPOSAL为不同参数表示提案；factor_adaptation_primitives_v41八数值checks通过，没读官方FIT，'
    '完整专家model/actualchecks/freeze/训练尚未完成，不称在训。Primary LoRA4.1eq3/4.2和作者Linear初始化/forward已读；'
    '四本任务目录窄同构未找到LoRA/frozen matrix factor adapter，旧V12零输出hiddenblock/field expansion与低秩条件head已存在，不能换名冒首创。'
    '21实际ownFIT专家schema均backbone.weights.0=[13,16,16]，只写shape/hash不公开权重；每field W0冻结，'
    'delta=transpose(B@A)，A[field,2,input] Gaussian，B[field,output,2]0，rank2/alpha2固定。'
    '只适配现有hidden矩阵，其他input/coordinate/bias/head/log_center/reference全部冻结；学习A/B vs同初始fixedA/B、'
    '同原始函数fullhidden-delta对照和actualV12 fullordinary控制必需，不声称等activecapacity。'
    '本地自训练checkpoint不是外部预训练，T2神经FIT父in-sample非OOF，森林仍actualrowexcluded。'
    '保完整七网络/round10Product/MDV2/旧Iron。\n\n'
    '下一短检查落实这条有依据有限结构：先再审source/capsule/matrix方向，必要完整function/gradient/rank/'
    '冻结base与reference/FIT-query隔离/fixed不读selection/save-load/actualordinary轨迹checks后独立freeze动态并行。'
    '16原单位MAE epochs、owninner0/2/4/8/12/16完成点freeze再blind，禁止rank/alpha/lr/seed/epoch扫参。'
    '低秩可欠拟合，不证明瓶颈/noise-floor/泛化；非完整TabPFN/论文DreamRSI。当前没有NN在训，'
    '正常阶段完成不是daemon故障，不恢复旧driver/audit；任务仍22点验收，不因负结果结束整体研究。\n\n')
old=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf-8')
marker='监督本对话 D:\\AI+钢铁 的10月2日研究'
index=old.rfind(marker)
if index<0:raise ValueError('Stable scope rules absent')
text=prefix+old[index:]
(ROOT/'SUPERVISOR.txt').write_text(text,encoding='utf-8')
automation=read(ROOT/'AUTOMATION_UPDATE.json');automation['prompt']=text
write(ROOT/'AUTOMATION_UPDATE.json',automation)
publisher=ROOT/'publish.py';source=publisher.read_text(encoding='utf-8')
anchor="AGG.update({'ROBUST_CONDITIONAL_HEAD_PROPOSAL.json'"
if anchor not in source:raise ValueError('Publisher scope anchor differs')
source=source.replace(anchor,"AGG.update({'FACTOR_ADAPTATION_ORIGIN_PROPOSAL.json','FACTOR_ADAPTATION_PRIMITIVE_GATE.json','FIT_ADAPTATION_MATRIX_SCHEMA.json','ROBUST_CONDITIONAL_HEAD_PROPOSAL.json'",1)
publisher.write_text(source,encoding='utf-8')
compile(source,str(publisher),'exec')
print(dict(root_reviewed=2383,next_full_model=False,next_numeric_checks=8,supervisor_updated=True))
