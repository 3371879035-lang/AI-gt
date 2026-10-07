"""Refresh this task's supervision with completed measurements and user context."""
from common import ROOT, read, write

review = read(ROOT/'CHECKPOINT_2100_V44_REVIEW.json')
state = read(ROOT/'CURRENT_PHASE.json')
state['preliminary_winner_vs_strong'] = review['winner'][0]['fold_deltas_vs_actual_previous_winner']
state['latest_measurement_review'] = 'CHECKPOINT_2100_V44_REVIEW.json'
state['full_root_review_pending_independent_audit'] = True
state['delivery_priority'] = 'Finish existing audit and truthful export/reproduction closeout; no new exploration after 21:00.'
write(ROOT/'CURRENT_PHASE.json', state)
prefix = ('最新21点实测覆盖：correction_risk_origin_v44已正常完成39inner+35unique blind，0trainingfail，原driver41596正常结束不重启。'
          '39/35共74产物尚待独立audit33912 created1790945773.6432478完成及root闭环，不先加registry。'
          '全部9new J曲线及完整outer所有role已亲读，PRE_METRIC_GATE先truth；winner对actualstrong三折[-.008625677070440929,-.02948111887398852,0]，'
          'mean-.012702265314809816。Jacobian风险相对配对普通风险有改善，却仍未胜强父；第三折全部0为继承，不推广、不出新ZIP、不扫lambda/seed/epoch。'
          'CHECKPOINT_2100_V44_REVIEW留全部9曲线与配对数据；完整FIT轨迹独立audit仍在进行，不称74全rootreview。'
          '用户新榜单截图第一96.5361、求放过第12为96.5134，差.0227，只作记录不进入reward/fit/选epoch。'
          '研究投入分散且C063匹配本地完整源/recipe仍缺；其桌面已知候选目录只有提交ZIP，不得拿CSV充同折对照。'
          '当前已过21:00，只完成既有审计和22点真实交付准备，不再开独立探索机制；未证明强父收益的研究模型不凑五个。'
          '优先核对自己的AUDIT_DRIVER/log/COMPLETED/FAILED，禁止重复启动；正常在运行无新结果短检查结束不等待。\n\n')
path = ROOT/'SUPERVISOR.txt'
old = path.read_text(encoding='utf-8')
path.write_text(prefix+old, encoding='utf-8')
automation=read(ROOT/'AUTOMATION_UPDATE.json')
automation['prompt']=prefix+old
write(ROOT/'AUTOMATION_UPDATE.json', automation)
print('Completed-measurement review and delivery priority saved; independent audit remains pending.')
