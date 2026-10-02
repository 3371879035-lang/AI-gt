"""Record actual launch/status and keep supervision prompt current."""
from pathlib import Path
from datetime import datetime
from common import ROOT,read,write,sha,alive
p=ROOT/'weight_distribution_origin_v39'
session=read(p/'SESSION.json');driver=read(p/'DRIVER.json')['identity']
if not alive(driver):raise RuntimeError('Recorded finite driver is not alive; inspect logs')
live=read(p/'LIVE.json') if (p/'LIVE.json').exists() else {}
inner=len(list((p/'results').glob('inner_*/RESULT.json')))
outer=len(list((p/'results').glob('outer_*/RESULT.json')))
errors=list((p/'results').glob('*/FAILED.json'))
if errors:raise RuntimeError('Read recorded failures before declaring healthy launch')
prior=read(ROOT/'CURRENT_PHASE.json')
write(ROOT/'CURRENT_PHASE.json',dict(phase=p.name,status='finite_training_active',
    driver_identity=driver,driver_alive=True,source_sha256=session['sources']['distribution_model.py'],
    inner_completed=inner,blind_completed=outer,failures=len(errors),
    root_reviewed_unique_jobs=2229,running_own_workers=len(live.get('running',{})),queued=live.get('queued'),
    checked_at=datetime.now().astimezone().isoformat(),latest_proposal='WEIGHT_DISTRIBUTION_ORIGIN_PROPOSAL.json',
    prior_root_review_closed=dict(phase=prior['phase'],source_sha256=prior['source_sha256'],
        root_interpretation_sha256=prior['root_interpretation_sha256'],unique_jobs=98),
    no_new_submission=True))
proposal=read(ROOT/'WEIGHT_DISTRIBUTION_ORIGIN_PROPOSAL.json')
proposal.update(status='full_source_engineering_actual_FIT_pairing_passed_independently_frozen_training_started',
    phase=p.name,driver_identity=driver,source_sha256=session['sources']['distribution_model.py'],
    full_engineering_tests=11,numerical_checks=8,actual_full_FIT_short_pairs=27,
    actual_ordinary_short_controls=9,all_short_ordinary_endpoint_tensors_and_curves_exact=True)
write(ROOT/'WEIGHT_DISTRIBUTION_ORIGIN_PROPOSAL.json',proposal)
current=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf8')
anchor='监督本对话 D:\\AI+钢铁 的10月2日研究'
tail=current[current.rfind(anchor):]
prefix=f"""最新阶段覆盖：weight_distribution_origin_v39已通过11完整工程tests+8数值checks及27actualFIT短配对/9ordinary controls，实际三fold三topology全两epoch轨迹/endpoint tensors exact后独立freeze、native Hidden启动driver{driver['pid']} created{driver['created']}，source{session['sources']['distribution_model.py']}。实时优先此绝对controller snapshot并核对自己的DRIVER创建时间/exe/cmdline/log；正常finite结束不重启，半批不冒完成。最新{inner}inner/{outer}blind完成、0fail，{len(live.get('running',{}))}ownworker执行，以实时snapshot为准。CPU/RAM动态max10各1thread，不干预其他AI。

新机制：actual same-FIT V12七专家ordinary continue/expand/hidden起点同预算16epoch轨迹，初始及每epoch收集trainable states；参数均值/实际full functionbank均值/固定8antithetic Gaussian full函数积分。moment mean/second和updated-mean deviations max8；covariance .5*(diag+DD.T/(retainedK-1))，早期actual retainedK是adaptation。原log_center/normalization/reference/oldIron均不入bank；每个函数先完整Product round10和MDV2恢复，再Time均值。ConstantAdamW非paperSGD，短bank不保证posterior/flatness/泛化，parametermean可能仅更早effectivecheckpoint。warmFIT parent in-sample ownFIT，明确非OOF；query真实ID缺席parentFIT。不扫window/rank/covscale/drawcount/seed/epochs。

本phase15有限configs×3fold共45inner，protected12含3强controls+3实际ordinary+6parameter/functionmean；三个unseenGaussian branches由同fold真实inner反馈排序。owninner0/2/4/8/12/16完成点选择，freeze后blindouter，outer不能挑decoder/mix/scale。PRE_METRIC_GATE要求18actualV12 ordinary inner/outer pred/ID/step/fullCURVES exact、六历史森林和actualT2 exact、所有new inner ordinary_endpoint全轨迹及decoder同bank事件exact、盲artifact/source/statehash先truth。querytruth及原689/官方不入worker/reward。finite exhaustion非learnedstop，static/learned相同不宣传policy收益。

全部REPORT后仅一次native Hidden启动audit_weight_distribution_v39.py，先运行guard_weight_audit_v39.py；无AUDIT_DRIVER/FAILED/COMPLETED才launch并记录真实identity/source/log。审计全部artifact/source/data/model/pred/curves/STAGES、saved inference/dualmetrics、全部selectedbank moments/完整函数decode重解；九训练前固定Gaussian inner完整轨迹重建，不泛称全NN重训。root亲读所有new curves/双metric/actualstrong父子/replay，维护reviewed_jobs和registry/因果proposal。有效负结果换实质机制不调失败参数；实现/审计错修复排除invalid，不当模型负结果。

此前V38 98全部独立审计并root解释完成；总2229actualuniquejobs已review含controls/refits不是2229算法。V33-V38完成drivers/audits不恢复；V38全部newTime/dual0，strongmean-.0039072630仅继承旧父，不推广。当前没有新official96.53或比赛ZIP，不凑5个。22点验收不变。

""".replace('\n+','\n')
(ROOT/'SUPERVISOR.txt').write_text(prefix+tail,encoding='utf8')
automation=read(ROOT/'AUTOMATION_UPDATE.json');automation['prompt']=prefix+tail
write(ROOT/'AUTOMATION_UPDATE.json',automation)
publisher=(ROOT/'publish.py').read_text(encoding='utf8')
publisher=publisher.replace("'robust_adaptation_v38')","'robust_adaptation_v38','weight_distribution_v39')")
publisher=publisher.replace("'robust_origin_v38'):","'robust_origin_v38','weight_distribution_origin_v39'):")
publisher=publisher.replace("AGG={","AGG={'ACTUAL_FIT_GATE.json','ORDINARY_TRAJECTORY_GATE.json','AUDIT_EVIDENCE.json',")
(ROOT/'publish.py').write_text(publisher,encoding='utf8')
print(dict(phase=p.name,driver=driver,inner_completed=inner,blind_completed=outer,running=len(live.get('running',{})),registry_not_inflated=2229))
