"""Record real completion and preliminary feedback, while full FIT audit runs."""
from common import ROOT,read,write,sha,alive
from datetime import datetime
p=ROOT/'relation_origin_v34'
report=read(p/'REPORT.json');gate=read(p/'PRE_METRIC_GATE.json')
if not gate['passed']:raise ValueError('Blind artifact controls must precede truth')
audit=read(p/'AUDIT_DRIVER.json')
results=[read(f) for f in sorted((p/'results').glob('*/RESULT.json'))]
if len(results)!=110:raise ValueError('Incomplete unique artifacts')
for r in results:
    out=p/'results'/r['id']
    for n,k in [('model.pkl','model_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256')]:
        if sha(out/n)!=r[k]:raise ValueError('Preliminary artifact identity')
    if r['sources']!=read(p/'SESSION.json')['sources']:raise ValueError('Source binding')
outer=read(p/'OUTER_REVIEW.json');replay=read(p/'POLICY_REPLAY.json')
review=dict(status='complete_metrics_and_curves_preliminary_full_FIT_audit_pending',
    unique_jobs=110,inner=57,blind_outer=53,training_failures=0,
    pre_metric_gate_sha256=sha(p/'PRE_METRIC_GATE.json'),outer_aggregates=outer['aggregates'],
    all_outer_role_metrics=outer['rows'],all_result_metrics=[dict(id=r['id'],stage=r['stage'],
        metrics=r.get('metrics'),selected=r['steps'],result_sha256=sha(p/'results'/r['id']/'RESULT.json')) for r in results],
    source_data_model_prediction_hashes_checked=True,complete_independent_FIT_rebuild=False,
    scientific_promotion=False,official_score_used=False,original689_used=False,
    interpretation=['Own-inner frozen winner mean strong-parent outer -0.0007802943556; weak-T2 +0.0008379358863 is not strong gain.',
        'Dev2 dedicated-readout own-inner +0.01238273585 vs actual strong parent becomes outer -0.0018792309663. No transferable gain established.',
        'Dev0 learned topology inner-selected20 becomes outer -0.02133389857 vs strong parent; dev1/2 learned Time choose0. PC Time all0.',
        'Independent direct graph representations remain below strongest local parent. Cannot describe all failures as only overfitting.',
        'Finished graph driver normal; previous interruption has a preserved recovery record. Full independent source-bound audit now active.',
        'All static/learned replay terminal best values equal. No proven policy uplift, no noise-floor calibration, no new ZIP.'])
write(p/'PRELIMINARY_FEEDBACK_REVIEW.json',review)
c=read(ROOT/'CURRENT_PHASE.json')
c.update(status='all_training_completed_independent_audit_active',driver_alive=False,
    new_workers_training=0,queued_jobs=0,completed_jobs=110,failed_jobs=0,active_audit=audit,
    independent_audit_alive=alive(audit['identity']),updated=datetime.now().astimezone().isoformat())
write(ROOT/'CURRENT_PHASE.json',c)
proposal=read(ROOT/'RELATION_GRAPH_ORIGIN_PROPOSAL.json')
proposal.update(status=c['status'],completed=True,full_independent_audit_complete=False,
    completed_unique_jobs=110,preliminary_feedback_review_sha256=sha(p/'PRELIMINARY_FEEDBACK_REVIEW.json'),
    preliminary_strong_parent_mean_delta=outer['aggregates'][0]['mean_delta_vs_actual_previous_winner'],
    scientific_promotion=False,new_submission_created=False)
write(ROOT/'RELATION_GRAPH_ORIGIN_PROPOSAL.json',proposal)
s=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf8')
override=(f"最新完成覆盖：relation_origin_v34于16:18正常完成57inner+53unique blind、0trainingfail，driver38112正常退出，不重启。"
    f"独立完整audit{audit['identity']['pid']} created{audit['identity']['created']} native Hidden启动，source{audit['source_sha256']}。"
    '优先核对AUDIT_DRIVER创建时间/exe/cmdline及audit.log/audit.stderr/COMPLETED/FAILED，不重复启动。'
    'root已亲读全部57inner指标/代表曲线与全部新Timeouter，110source/hash preliminary gate有效；完整FIT-net/events审计尚在进行，不能先加110到registry或称全部独立rootreview。'
    'winner对strong[-.0004616521005,0,-.0018792309663] mean-.0007802943556，弱T2+.0008379358863不是stronggain。'
    'dev2 readout inner+.01238273585在outer-.0018792309663；dev0 learnedgraph inner正转outer-.02133389857，PC Time全0，不推广不出ZIP、不扫T2G宽/深/lr/seed/epoch。'
    'static/learnedterminal全同，不宣称policy收益。完整审计完成后root解释并更新registry；有效负结果需实质新表示/监督/结构/起点，不能等旧driver或误判正常结束为故障。'
    '目前模型训练已完成，两个完整审计在运行；没有新一轮模型在训，不能把审计当训练。\n\n')
s=override+s
(ROOT/'SUPERVISOR.txt').write_text(s,encoding='utf8')
a=read(ROOT/'AUTOMATION_UPDATE.json');a['prompt']=s;write(ROOT/'AUTOMATION_UPDATE.json',a)
t=(ROOT/'publish.py').read_text(encoding='utf8')
t=t.replace("'GRAPH_AUDIT_INTERRUPTION_RECOVERY.json'})","'GRAPH_AUDIT_INTERRUPTION_RECOVERY.json','PRELIMINARY_FEEDBACK_REVIEW.json'})")
(ROOT/'publish.py').write_text(t,encoding='utf8')
print(dict(completed=110,full_audit_active=alive(audit['identity']),promotion=False))
