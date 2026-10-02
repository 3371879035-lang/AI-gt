"""Record real finite V44 state without promoting a partial batch."""
from datetime import datetime
from common import ROOT,read,write,sha,alive
p=ROOT/'correction_risk_origin_v44'
session=read(p/'SESSION.json');driver=read(p/'DRIVER.json')['identity']
live=read(p/'LIVE.json') if (p/'LIVE.json').exists() else {}
inner=len(list((p/'results').glob('inner_*/RESULT.json')))
outer=len(list((p/'results').glob('outer_*/RESULT.json')))
failures=[str(path.relative_to(p)) for path in (p/'results').glob('*/FAILED.json')]
completed=(p/'REPORT.json').exists()
driver_alive=alive(driver)
audit=read(p/'AUDIT_DRIVER.json') if (p/'AUDIT_DRIVER.json').exists() else None
current=dict(phase=p.name,status='finite_completed_pending_independent_audit_and_root_review' if completed else 'finite_training_active',
    driver_identity=driver,driver_alive=driver_alive,source_sha256=session['sources']['risk_model.py'],
    inner_completed=inner,blind_completed=outer,failures=failures,root_reviewed_unique_jobs=2545,
    own_running_workers=len(live.get('running',{})),own_queued_jobs=live.get('queued'),
    peak_parallel=live.get('peak_parallel'),aggregate_CPU=live.get('cpu_percent'),free_RAM_GB=live.get('free_gb'),
    checked_at=datetime.now().astimezone().isoformat(),no_new_submission=True,
    audit_scheduled_once_after_REPORT=True,audit_identity=audit['identity'] if audit else None,
    audit_completed=(p/'AUDIT_COMPLETED.json').exists(),audit_failed=(p/'AUDIT_FAILED.json').exists(),
    root_current_phase_review_complete=False,latest_proposal='CORRECTION_JACOBIAN_RISK_PROPOSAL.json')
write(ROOT/'CURRENT_PHASE.json',current)
proposal=read(ROOT/'CORRECTION_JACOBIAN_RISK_PROPOSAL.json')
proposal.update(status=current['status'],full_model_implemented=True,independently_frozen=True,
    actual_FIT_training_started=True,phase=str(p),source_sha256=session['sources']['risk_model.py'],
    unittest_methods=10,actual_FIT_risk_pairs=9,actual_historical_short_controls=9,
    raw_coordinate_value_exact_local_affine_chart=True,extra_label_free_forward_double_backward_not_equal_compute=True,
    prospective_full_trajectory_audit_jobs=read(p/'AUDIT_PLAN.json')['complete_inner_trajectory_jobs'],
    initial_derivative_float32_energy_tolerance=1e-14,
    pre_freeze_protocol_repair_sha256=sha(p/'PRE_FREEZE_REPAIR.json'),
    current_completed_inner=inner,current_completed_blind=outer,scientific_promotion=False,new_submission_created=False)
write(ROOT/'CORRECTION_JACOBIAN_RISK_PROPOSAL.json',proposal)
prefix=(
    f'最新实际阶段：correction_risk_origin_v44已独立freeze并native Hidden启动driver{driver["pid"]} created{driver["created"]}，'
    f'source{session["sources"]["risk_model.py"]}。最新{inner}inner/{outer}blind完成、{len(failures)}失败，'
    f'{len(live.get("running",{}))}本任务worker/{live.get("queued")}queued，以实时snapshot为准，不把半批当完成。'
    '优先该绝对controller snapshot/自己DRIVER创建时间exe cmdline与日志。正常finite完成不重启；CPU/RAM逐job动态最多10worker1thread，'
    '资源门控队列不称训练，不抢停其他AI、不改freeze。10model tests含8primitive、9actualFIT两epoch风险配对及9actual旧短轨迹controls通过，'
    '只是工程证据。21点不新开独立探索，22点验收不变。\n\n'
    'V44改变函数风险：21FIT-scaled continuous坐标，learned-minus-frozen smooth Time correction平方inputJacobian，lambda1固定，'
    '原MAE/同unit风险、actualaffine/cubic/shared起点；oldIron/完整七专家Productround10/MDV2保留。'
    'raw值用准确localaffine chart保持历史坐标bitexact，导数FITscale固定；reference参数冻结但inputgraph保留。'
    '离散spout不求导，不对rounded完整parent求导，不声称globalLipschitz/物理derivative。'
    '每batch额外label-free FITforward和doublebackward，rows/init/optimizersteps配对但不等计算量。'
    '第一tiny初始导数energy1.73e-23、实际FIT2.38e-18触发过精确零/过紧assert；在freeze前修正为FP32nearzeroenergy1e-14，'
    '完整初始函数仍bitexact，未改risk公式/λ/预算。PRE_FREEZE_REPAIR留证，不当效能失败。\n\n'
    '三actualclass的ordinary lambda0直接走历史源；六V41affine、十八V43edge、十八V12普通全轨迹与forest/T2/全部blind hashes'
    '必须先过PRE_METRIC_GATE才读outertruth。有限13arm共39inner，初33含Jaffine，ownfold实际feedback排序Jcubic/shared后冻结epoch，'
    'blindunique预算35，是否完成看REPORT。只owninner选0/2/4/8/12/16，outer/official/原689不进reward。'
    'finitegrammar exhausted不是learnedstop。NeuralFITparent in-sample ownFIT非OOF；forest仍actualrowexcludedOOF。\n\n'
    'REPORT后本地frozencontroller只启动一次audit_correction_jacobian_v44.py，session绑定audit source hash。'
    '下一检查核对AUDIT_LAUNCH/AUDIT_DRIVER真实identity和log/COMPLETED/FAILED，禁止重复启动。'
    '独立audit检查全部artifact/hash/selected参数与FIT坐标/保存推理/双metric，以及训练前固定9newinner完整FIT轨迹，'
    '不是全部NN重建；audit错修复协议并排除invalid证据，不当模型失败。root随后亲读全部新curves、actualordinary/strong父子及replay再加registry。'
    '此前2545actualuniquejob已rootreview含controls/refits，不是2545算法；本批未审计完成不能计入。'
    '有效正证据优先少量完整train/export/盲确认，负结果不扫此λ/grid/seed/epoch挽救；21点之后收尾，不新开机制。\n\n')
old=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf8');marker='监督本对话 D:\\AI+钢铁 的10月2日研究'
index=old.rfind(marker)
if index<0:raise ValueError('Stable rules absent')
text=prefix+old[index:];(ROOT/'SUPERVISOR.txt').write_text(text,encoding='utf8')
automation=read(ROOT/'AUTOMATION_UPDATE.json');automation['prompt']=text;write(ROOT/'AUTOMATION_UPDATE.json',automation)
publisher=ROOT/'publish.py';t=publisher.read_text(encoding='utf8')
t=t.replace("'hidden_edge_v43')","'hidden_edge_v43','correction_jacobian_v44')")
t=t.replace("'hidden_edge_origin_v43'):","'hidden_edge_origin_v43','correction_risk_origin_v44'):")
if "'AUDIT_LAUNCH.json'" not in t:t=t.replace('AGG.update({',"AGG.update({'AUDIT_LAUNCH.json',",1)
publisher.write_text(t,encoding='utf8');compile(t,str(publisher),'exec')
print(dict(phase=p.name,driver_alive=driver_alive,inner=inner,blind=outer,failures=failures,root_previous_jobs=2545))
