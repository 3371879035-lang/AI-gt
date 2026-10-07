"""Persist precise current state and supervisor instructions without touching running sources."""
from datetime import datetime
from common import ROOT,read,write,sha,alive
phase=ROOT/'whole_support_origin_v35'
driver=read(phase/'DRIVER.json')['identity'];live=read(phase/'LIVE.json')
if not alive(driver):raise ValueError('Own new driver is not alive')
audits=[]
for name in ('arithmetic_origin_v33','relation_origin_v34'):
    p=ROOT/name;d=read(p/'AUDIT_DRIVER.json');ident=d.get('identity',d)
    audits.append(dict(phase=name,identity=ident,alive=alive(ident),
        completed=(p/'AUDIT_COMPLETED.json').exists(),failed=(p/'AUDIT_FAILED.json').exists(),
        root_interpreted=(p/'ROOT_CURVE_INTERPRETATION.json').exists()))
state=dict(phase=phase.name,controller=str(phase/'controller.py'),
    status='finite_training_active' if live['running'] else 'finite_queue_resource_gated',
    driver_identity=driver,driver_alive=True,new_workers_training=len(live['running']),
    queued_jobs=live['queued'],completed_inner=len(list((phase/'results').glob('inner_*/RESULT.json'))),
    completed_outer=len(list((phase/'results').glob('outer_*/RESULT.json'))),
    failed_jobs=len(list((phase/'results').glob('*/FAILED.json'))),
    source_sha256=sha(phase/'snapshot/whole_model.py'),session_sha256=sha(phase/'SESSION.json'),
    engineering_tests=read(phase/'TESTS.json'),actual_FIT_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),
    prior_audits=audits,scientific_promotion=False,new_submission_created=False,
    updated=datetime.now().astimezone().isoformat())
write(ROOT/'CURRENT_PHASE.json',state)
p=read(ROOT/'WHOLE_SUPPORT_ORIGIN_PROPOSAL.json')
p.update(status=state['status'],training_queue_launched=True,training_started=bool(live['running'] or state['completed_inner']),
         phase=str(phase),driver_identity=driver,source_sha256=state['source_sha256'])
write(ROOT/'WHOLE_SUPPORT_ORIGIN_PROPOSAL.json',p)
header=f'''最新阶段覆盖：whole_support_origin_v35已独立冻结并native Hidden启动driver{driver['pid']} created{driver['created']}，source{state['source_sha256']}。实时状态{state['status']}，{state['completed_inner']}inner完成/{state['completed_outer']}blind完成，{state['new_workers_training']}worker/{live['queued']}queued；以实时snapshot为准，不把资源门控队列说成训练。CPU<75%且freeRAM>4.5GB才启动，max10单thread；整机忙时本地driver自动等资源，Codex短检查不循环等、不抢停他人进程。11工程tests+15actualFIT短配对与75显式delete-one等式通过，不是分数证明。优先本phase绝对controller snapshot/自己DRIVER identity/log/RESULT/FAILED，不重复启动。

新机制是全部FIT支持的可微预测头适配＋解析delete-one风险训练Transformer表示，普通in-sample风险同初始化/预算对照、fixed表示对照、PC，同legalT2 Time/dual残差及raw22独立dual。旧bayes_global/local posterior已有可微求解，不能冒首次；新风险为固定n*.01 penalty的精确条件头删除公式，不是n-1重标、精确L1或端到端honesty。400wholeFIT updates，0/50/100/200/400仅owninner选择，未见PC三个origin由ownfold真实feedback排序。所有querytruth/外部数据权重/官方分/原689不进worker/reward。双目标真实Iron探索但不得宣传未测的增益。实际V30六fullcurve/events控制、森林六、actualT2必须通过盲PRE_METRIC_GATE再metrictruth。冻结controller的legacy字段six_actual_V28_full_trajectories_exact及initial_fixed_dynamic_label_difference是模板命名，不代表V28/新retrieval；实际gate循环核对V30，读实测loop不要宣传错名，模型/公式没有因此改变。

本批全部REPORT完成后仅一次native Hidden启动audit_whole_support_v35.py，记录AUDIT_DRIVER identity/source与日志，不能同时重复。审计所有artifact/source/data/state/hash/saved inference及双目标metrics，仅9提前固定inner完整轨迹重建（Time普通/删除及dual删除×3fold）；不是全训练轨迹重建，不用全量重复训练代替必要检查。完成后root亲读所有新curves/配对/实际strong父子/真实replay，记录conditional-head训练与inner差别/完整FITexposure/implicit梯度/leverage/floor。未有合格candidate，不回灌outer调mix。若正向强父证据先固定少量完整候选full-export/可选封闭确认，负证据换实质机制，不扫本配方seed/lr/ridge/epoch。

此前V34的57inner+53blind0fail已结束，driver38112不重启；audit34068和V33 audit41288的真实最新状态在CURRENT_PHASE.prior_audits。二者完整审计未完成前不把86/110加registry，完成后root解释再记录。旧32448/40032中断cause unknown、保留产物9补跑0完成重复，不猜OOM/他人原因。用户最新要求最后激进且贪心；执行应集中深入学习机制/双目标分支，不把多算法短试冒充分TabPFN，不承诺96.53。

'''
old=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf8')
tail=old[old.rfind('监督本对话 D:\\AI+钢铁 的10月2日研究'):]
(ROOT/'SUPERVISOR.txt').write_text(header+tail,encoding='utf8')
a=read(ROOT/'AUTOMATION_UPDATE.json');a['prompt']=header+tail;write(ROOT/'AUTOMATION_UPDATE.json',a)
publisher=ROOT/'publish.py';code=publisher.read_text(encoding='utf8')
code=code.replace("AGG.update({'RELATION_GRAPH_ORIGIN_PROPOSAL.json',",
    "AGG.update({'WHOLE_SUPPORT_ORIGIN_PROPOSAL.json','RELATION_GRAPH_ORIGIN_PROPOSAL.json',")
code=code.replace("'relation_graph_v34',","'whole_support_v35','relation_graph_v34',")
code=code.replace("'relation_origin_v34',","'whole_support_origin_v35','relation_origin_v34',")
publisher.write_text(code,encoding='utf8')
print(dict(phase=state['phase'],status=state['status'],workers=state['new_workers_training'],
           queued=state['queued_jobs'],completed=state['completed_inner']))
