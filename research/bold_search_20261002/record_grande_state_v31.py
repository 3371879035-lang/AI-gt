"""Current finite driver state and paired negative evidence; no implied official gain."""
from datetime import datetime
from common import ROOT,read,write,sha,alive
phase=ROOT/'grande_origin_v31';driver=read(phase/'DRIVER.json');completed=(phase/'REPORT.json').exists()
if not alive(driver['identity']) and not completed:raise ValueError('Unexpected driver exit; inspect own identity/log')
live=read(phase/'LIVE.json') if (phase/'LIVE.json').exists() else {};running=len(live.get('running',{}))
source_hash=read(phase/'SESSION.json')['sources']['grande_model.py']
current=dict(phase='grande_origin_v31',controller=str(phase/'controller.py'),
    status='completed_pending_independent_audit' if completed else 'finite_driver_active_dynamic_training_queue',
    driver_identity=driver['identity'],driver_alive=alive(driver['identity']),new_workers_training=running,
    queued_jobs=live.get('queued'),source_sha256=source_hash,session_sha256=sha(phase/'SESSION.json'),
    engineering_tests=read(phase/'TESTS.json'),actual_FIT_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),
    prior_root_reviewed_jobs=read(ROOT/'PHASES_REVIEWED.json')['total_actual_unique_jobs_reviewed'],
    scientific_promotion=False,new_submission_created=False,updated=datetime.now().astimezone().isoformat())
write(ROOT/'CURRENT_PHASE.json',current)
p=read(ROOT/'GRADIENT_HARD_TREE_ORIGIN_PROPOSAL.json');p.update(status=current['status'],driver_identity=driver['identity'],
    training_started=running>0,completed=completed,source_sha256=source_hash)
write(ROOT/'GRADIENT_HARD_TREE_ORIGIN_PROPOSAL.json',p)
scout=read(ROOT/'GITHUB_METHOD_SCOUT_20261002.json')
for r in scout['authors_repositories']:
    if r['name']=='GRANDE':r['actual_status']='Independent hard tree implementation,30 engineering checks and6 actual FIT paired gates passed; frozen finite driver launched, current training count in CURRENT_PHASE.'
    if r['name']=='TabPFN-2.5':r['actual_status']='Small V30 adaptation39inner+35blind completed and independently exact-FIT rebuilt; root interpretation found no reliable strong-parent gain, not a competition candidate.'
write(ROOT/'GITHUB_METHOD_SCOUT_20261002.json',scout)
for name in ('AXIAL_CONTEXT_ORIGIN_PROPOSAL.json','LEARNED_SUPPORT_RETRIEVAL_ORIGIN_PROPOSAL.json'):
    prior=read(ROOT/name);prior.update(status='completed_root_reviewed_no_promotion',independent_audit_complete=True,scientific_promotion=False,new_submission_created=False)
    write(ROOT/name,prior)
tail=(ROOT/'SUPERVISOR.txt').read_text().split('监督本对话',1)[1]
head=(f"最新阶段覆盖：grande_origin_v31已独立freeze并启动finite controller driver{driver['identity']['pid']} created{driver['identity']['created']}，source{source_hash}。"
    '优先该绝对controller.py snapshot，核对本任务DRIVER身份/log/RESULT/FAILED，不重复启动。CPU/RAM动态逐job开训；driver活着但0worker可能等资源，不能称模型在训或失效。30工程checks和6actualFIT四机制配对已过；测试量化API形状错误在官方数据/freeze前修正，不计模型失败。源码准备或queue不能冒充已完成。正常有限driver完成不重启。\n\n'
    '新独立函数类借鉴作者GRANDE：32棵depth3 full non-oblivious硬axis树，exact onehot selector与round forward，softmax/softsign backward STE；这不是hard函数的真实导数。'
    'sameinit fixedrouting uniform、learnedrouting uniform、learnedglobal、activeleaf instanceweight；raw22独立dual和legalOOFTimeoutputoffset。FITmean/std/category与FITquantile初始化，仅官方FIT。'
    '随机小leaf允许初始routing梯度，Time减去冻结同初始random reference而step0exactT2；reference非部署权重不可更新。所有outer和inner只用自己的合法FIT teacher，旧Ironexact，direct忽略NaNparent。'
    '120fullFITsteps原单位MAE/mean，Adam.01固定不扫参数；owninner选0/20/40/80/120，freeze后blindrefit。'
    '本地Bayesian吸收自己同fold实际inner反馈，排序两个未见leafweight分支；finiteexhaustion不是learnedstop。PRE_METRIC_GATE精确历史V28/森林/T2及blindhash先于metrictruth。'
    '不冒完整作者GRANDE/论文DreamRSI或分数96.53保证。\n\n'
    'V29正常完成45inner+41blind、V30完成39inner+35blind，全160实际uniquejob source/data/model/pred/hash及完整neuralFIT轨迹/tensors已独立重建/root解释。'
    'root累计1499含controls/refits不是1499算法。V29winner对strong均值-.00462955894；V30对T2+.00152200908但对更强actualstrong-.000096221165，不能用较弱父收益推广。'
    'V30单个alternating外层roledev2正向只是诊断，不可outer事后选角色/mix作为候选。DirectFIT/inner均弱，不证明仅过拟合；机制/PC/邻居确有变化。'
    'static/learnedterminal相同不宣传policyuplift。拒绝扫旧context/key/thinkingrow/layers/seed/epoch。审计3512/18260已正常结束不重启；V29原4608退出原因仍未知，22完成未重训，仅补19缺失。\n\n'
    'V31 REPORT完成后运行一次launch_grande_audit_v31.py（准备脚本prepare_grande_audit_v31已审查），仅在无AUDIT_DRIVER/FAILED/COMPLETED时启动。'
    '审计全部source/data/models/pred/完整120steps与net/reference tensors exact及pairedcontrols；CPU/RAM不够可等下次，不盲恢复。'
    'root亲读新curve FIT/inner、actual feature turnover/threshold/leaves/weight motion、floor/pairedstrong/replay，维护reviewed_jobs和registry。'
    '有有效负结果当轮换实质监督/函数类，经primarysource/历史同构/tests后独立freeze有限新线，不扫失败treecount/depth/lr/seed/steps。'
    '当前没有新比赛ZIP；达到96.53仍需官方实际提交，official数字不能进入reward。\n\n')
supervisor=head+'监督本对话'+tail;(ROOT/'SUPERVISOR.txt').write_text(supervisor,encoding='utf8')
auto=read(ROOT/'AUTOMATION_UPDATE.json');auto['prompt']=supervisor;write(ROOT/'AUTOMATION_UPDATE.json',auto)
print(current)
