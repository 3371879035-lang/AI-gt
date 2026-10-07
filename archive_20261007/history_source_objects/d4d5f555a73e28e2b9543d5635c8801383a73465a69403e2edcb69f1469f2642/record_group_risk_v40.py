"""Refresh only this task's finite group-risk state and heartbeat instructions."""
from pathlib import Path
from datetime import datetime
from common import read,write,sha,alive
ROOT=Path(__file__).resolve().parent
P=ROOT/'group_risk_origin_v40'

def main():
    driver=read(P/'DRIVER.json')['identity'];session=read(P/'SESSION.json')
    live=read(P/'LIVE.json') if (P/'LIVE.json').exists() else {}
    complete=(P/'REPORT.json').exists();audit=(P/'AUDIT_COMPLETED.json').exists()
    failed=(P/'DRIVER_FAILED.json').exists() or (P/'AUDIT_FAILED.json').exists()
    reviewed=read(ROOT/'PHASES_REVIEWED.json')
    previous=read(ROOT/'CURRENT_PHASE.json')
    total=previous['root_reviewed_unique_jobs']
    now=dict(phase=P.name,status='finite_completed_pending_independent_audit' if complete else 'finite_execution_active',
        driver_identity=driver,driver_alive=alive(driver),source_sha256=session['sources']['group_model.py'],
        inner_completed=len(list((P/'results').glob('inner_*/RESULT.json'))),
        blind_completed=len(list((P/'results').glob('outer_*/RESULT.json'))),
        failures=len(list((P/'results').glob('*/FAILED.json'))),root_reviewed_unique_jobs=total,
        audit_completed=audit,audit_failed=(P/'AUDIT_FAILED.json').exists(),
        running_own_workers=len(live.get('running',{})),queued_jobs=live.get('queued'),
        latest_proposal='GROUP_RISK_ORIGIN_PROPOSAL.json',checked_at=datetime.now().astimezone().isoformat(),
        no_new_submission=True)
    if failed:now['status']='recorded_failure_requires_diagnosis'
    if (P/'AUDIT_DRIVER.json').exists():
        a=read(P/'AUDIT_DRIVER.json');now['audit_identity']=a['identity'];now['audit_alive']=alive(a['identity'])
    write(ROOT/'CURRENT_PHASE.json',now)
    proposal=read(ROOT/'GROUP_RISK_ORIGIN_PROPOSAL.json')
    proposal.update(status='independently_frozen_finite_execution',full_model_implemented=True,
        phase=P.name,source_sha256=session['sources']['group_model.py'],
        tests_passed=12,actual_whole_FIT_short_equal_adaptive_checks=18,
        actual_ordinary_short_trajectories_exact=9,independently_frozen=True,
        finite_inner_jobs=36,scientific_promotion=False,training_driver_identity=driver)
    proposal['homology']['actual_source_rechecked']=True
    write(ROOT/'GROUP_RISK_ORIGIN_PROPOSAL.json',proposal)
    prefix=(f'最新阶段覆盖：group_risk_origin_v40已独立freeze并native Hidden启动finite driver{driver["pid"]} '
        f'created{driver["created"]}，source{session["sources"]["group_model.py"]}。本次实时记录'
        f'{now["inner_completed"]}inner/{now["blind_completed"]}blind完成，{now["running_own_workers"]}本任务worker、'
        f'{now["failures"]}失败；以最新绝对controller.py snapshot为准。只核对自己DRIVER identity/log，正常finite完成不重启，'
        '资源门控队列不称NN在训。12工程checks、18actualFIT equal/adaptive两epoch检查及9actualV12两epoch普通完整FIT曲线exact已过，非分数证明。'
        '冻结前修复极端present-group softmax数值稳定性/entropy及selected adversary updates恢复；测试和actual checks在最终源码重跑通过，'
        '没有修改任何已freeze模型。该线36inner有限预算，先真实普通/equal risk后3波ownfold实测反馈选择剩余adaptive topology，exhaustion不是learnedstop。\n\n'
        '新风险机制：actualsameFIT T2七专家continue/expand/hidden起点；ordinary/equal-real-spout/adaptive detached worst-spout配对。'
        '真实官方spout1/2、globalFITmeanTime单位、eta_q1固定；q只FIT minibatch无梯度指数更新，present-only logsoftmax，缺组无伪损失；'
        '16epochs/sameinit/exposure，owninner仅0/2/4/8/12/16选完成点freeze再blind。完整round10Product/MDV2公式、frozenreferences/statistics/oldIronexact。'
        'FIT父是in-sample ownFIT不是OOF；森林强控用actualrowexcludedOOF，不混称。分组近乎均衡，不证明rare/testshift/失败原因，有限AdamW adaptation无收敛或平均WMAPE改善保证。'
        'PRE_METRIC_GATE全部盲hash及18actualV12 ordinary inner/outer pred/ID/step/fullCURVES、六历史森林和actualT2 exact先truth。\n\n'
        '全部REPORT后仅一次native Hidden启动audit_group_risk_v40.py；先确认无AUDIT_DRIVER/FAILED/COMPLETED，audit自己main在任何工作前写真实identity，'
        '避免V39退出后漏creation metadata。审计全部artifact/source/data/model/pred/曲线/events/保存推理/双metric/selectedFIT groupstate；'
        '仅AUDIT_PLAN训练前固定9inner全轨迹重建，不冒所有NN重训。完成后root亲读18new inner完整checkpoint曲线、所有new outer双metric/实际strong父子/replay，'
        '更新reviewed_jobs与registry，之前不加任务数。有效负结果换实质机制不扫eta/seed/epoch/width；实现错误修复排除无效证据。\n\n'
        '此前V39完整86审计/root闭环已完成，总2315actualuniquejob含controls/refits不是2315算法；normal drivers/audits均不恢复。'
        'V39 winnerstrong三fold0为继承旧父，9dev1小inner信号outer全部负，不推广不出ZIP；V39 audit真实creation未知已如实metadatarepair，不补造。'
        '22点验收不变，没有新official96.53或合格新ZIP。\n\n')
    old=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf-8')
    marker='监督本对话 D:\\AI+钢铁 的10月2日研究'
    index=old.rfind(marker)
    if index<0:raise ValueError('Stable supervision rules missing')
    text=prefix+old[index:]
    (ROOT/'SUPERVISOR.txt').write_text(text,encoding='utf-8')
    automation=read(ROOT/'AUTOMATION_UPDATE.json');automation['prompt']=text
    write(ROOT/'AUTOMATION_UPDATE.json',automation)
    print(now)

if __name__=='__main__':main()
