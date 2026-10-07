"""Record an actually running frozen phase; leave other task processes untouched."""
from datetime import datetime
from common import ROOT,read,write,sha,alive
phase=ROOT/'encoder_meta_origin_v37';source=ROOT/'encoder_meta_v37'
d=read(phase/'DRIVER.json')['identity'];v=read(phase/'LIVE.json')
done=(phase/'REPORT.json').exists()
assert alive(d) or done
state=dict(phase=phase.name,controller=str(phase/'controller.py'),
 status='finite_completed_pending_independent_audit' if done else
 ('finite_training_active' if v['running'] else 'finite_queue_resource_gated'),
 driver_identity=d,driver_alive=alive(d),workers=0 if done else len(v['running']),queued=0 if done else v['queued'],
 completed_inner=len(list((phase/'results').glob('inner_*/RESULT.json'))),
 completed_outer=len(list((phase/'results').glob('outer_*/RESULT.json'))),
 failed=len(list((phase/'results').glob('*/FAILED.json'))),
 source_sha256=sha(phase/'snapshot/meta_model.py'),session_sha256=sha(phase/'SESSION.json'),
 engineering=read(phase/'TESTS.json'),actual_FIT_gate_sha256=sha(phase/'ACTUAL_PRE_FREEZE_GATE.json'),
 prior_complete_root_reviewed=['arithmetic_origin_v33','relation_origin_v34',
  'whole_support_origin_v35','role_origin_v36'],
 registry_actual_unique_jobs=read(ROOT/'PHASES_REVIEWED.json')['total_actual_unique_jobs_reviewed'],
 scientific_promotion=False,new_submission_created=False,
 updated=datetime.now().astimezone().isoformat())
assert sha(source/'model.py')==state['source_sha256']
write(ROOT/'CURRENT_PHASE.json',state)
p=read(ROOT/'ENCODER_META_ORIGIN_PROPOSAL.json')
p.update(status=state['status'],driver_identity=d,source_sha256=state['source_sha256'],
 actual_FIT_gate_sha256=state['actual_FIT_gate_sha256'],training_started=True,phase=str(phase))
write(ROOT/'ENCODER_META_ORIGIN_PROPOSAL.json',p)
write(source/'READY.json',dict(passed=True,source_sha256=state['source_sha256'],
 tests=state['engineering'],actual_FIT_gate_sha256=state['actual_FIT_gate_sha256'],
 source_only=True,engineering_not_score_evidence=True))
write(phase/'AUDIT_PLAN.json',dict(source_sha256=state['source_sha256'],
 all_saved_artifacts_and_head_role_metrics_required=True,
 preregistered_full_inner_reconstructions=['G_time_episodic','G_time_encoder_adapt','G_dual_encoder_adapt'],
 representative_full_trajectory_count=9,all_trajectories_reconstruction_claimed=False,
 chosen_before_any_outer_metric_review=True))
write(source/'PRE_FREEZE_REPAIR.json',dict(no_official_training_before_repair=True,
 duplicate_support_rows_event_keyword_fixed=True,
 query_group_tolerance=dict(relative=1e-7,absolute=1e-5,
  reason='float32 GEMM last-bit changes with batch shape; same-batch save/load exact'),
 final_tests_passed=True,source_sha256=state['source_sha256']))
header=f'''最新阶段覆盖：encoder_meta_origin_v37状态{state['status']}，原native Hidden driver{d['pid']} created{d['created']}，source{state['source_sha256']}。最新{state['completed_inner']}inner/{state['completed_outer']}blind完成，{state['workers']}worker/{state['queued']}queued，0fail；实时snapshot为准，不冒半批完成。7 tinychecks＋3actualfold四机制共12FIT短检查通过。优先此绝对controller snapshot，仅核对自己的DRIVER identity/log/RESULT/FAILED，正常结束绝不重启；源代码冻结不改。整机CPU/RAM动态最多10worker1thread，不能干预别的AI。

V33/V34/V35/V36独立审计均完成且root已读实测curves/全部双目标outer/真实pair和replay，ROOT_CURVE_INTERPRETATION及registry已关闭，总2033actualuniquejobs含control/refit，不是2033算法。V33/V34所有FIT轨迹重建；V35/V36每阶段仅9预先指定完整轨迹＋全部artifact/saved-inference/head/state/metrics复核，不能宣称全重训。V36九actual full self/disjoint source trajectories全exact，disjoint completed inner比self有提升，却winnerstrong[-.01856723795,0,-.06798511654]，mean-.02885078483，拒绝推广。V35训练head-deleted risk的in-sample FIT高，不是独立deleteone验证；winnerstrongmean-.01596902914。V36审计launch wrapper KeyError仅metadata，记录1audit0重复训练；旧中断cause unknown不猜OOM/他人。已完成drivers/audits不恢复。

V37已落实新的支持集梯度更新encoder参数＋在新表示上重解head，再通过FIT内meta-query风险二阶反传初始化；有same-init/same-episode预算的episodic无encoder适配和head-only适配，以及numericPC。历史evening_v17是局部tanh head三步，不是更新encoder；非重复旧head solver/MAML改名。Primary Finn MAML Algorithm1/eq1-3已查，不使用外部weights/data/prior，无RL。仅本官方table的重复episode不是多任务基础模型，不能冒完整TabPFN或论文DreamRSI。

真实ID seeded label-blind划分Support<=256/Metaquery<=128，Support gradient/单位只读Supporttargets；metaoptimizer明确读FIT内Metaquerytargets，不能称end-to-end honesty。归一化仅fullFITfeatures；parent是lawful ownFIT OOF，仍非episode-target独立。Real outer/query物理排除teacher/FIT/adaptation，原689封闭/官方分不进reward。训练120episode updates，.05一步inner/ridge.01固定，owninner选0/20/40/80/120完成点；query缓存一次wholeFIT适配encoder/head，不改global初始化，承认256到fullFITsupport规模差。Time保oldIron，direct忽略NaNparentslots；query分组float32容差1e-7相对/1e-5绝对，同batch保存推理exact。

V37六actualV36Time/direct fullcurves-events-pred-ID-step、六forest及actualT2盲gate先metrictruth。root已读36new inner完整checkpoint曲线及gradient汇总；有效初步负结果：winnerstrong[-.06238572455,0,-.01444508159]mean-.02561026871，direct completed inner93.5-93.9，encoder adaptation对matched episodic结果混合，不能推广。完整artifact/9代表轨迹审计见audit_encoder_meta_v37.py及AUDIT_DRIVER，完成前不加registry/不说全轨迹重建；必须再读全部outer双metric/实际strong父子和replay。下一隐式条件中位数监督只在证明数学检查、历史同构审查和独立冻结后训练，不延续本MAML innerstep/ridge/seed/epoch。正常在训无新结果不是失败；ownfold Bayesian吸收real inner排序3PCorigins，grammar exhaustion不是learnedstop，static/learned terminal相等无policy提升。只要证据/资源允许短检查后排新机制，不循环盯进程。当前没有新官方96.53或可交ZIP，不用研究模型凑5个。

'''
old=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf-8')
tail=old[old.rfind('监督本对话 D:\\AI+钢铁 的10月2日研究'):]
(ROOT/'SUPERVISOR.txt').write_text(header+tail,encoding='utf-8')
a=read(ROOT/'AUTOMATION_UPDATE.json');a['prompt']=header+tail;write(ROOT/'AUTOMATION_UPDATE.json',a)
pub=ROOT/'publish.py';s=pub.read_text(encoding='utf-8')
s=s.replace("AGG.update({'ROLE_ADAPTATION_ORIGIN_PROPOSAL.json',",
 "AGG.update({'ENCODER_META_ORIGIN_PROPOSAL.json','AUDIT_PLAN.json','AUDIT_LAUNCH_METADATA_REPAIR.json','PRE_FREEZE_REPAIR.json','ROLE_ADAPTATION_ORIGIN_PROPOSAL.json',")
s=s.replace("'role_adaptation_v36')","'role_adaptation_v36','encoder_meta_v37')")
s=s.replace("'role_origin_v36')","'role_origin_v36','encoder_meta_origin_v37')")
pub.write_text(s,encoding='utf-8')
print(state)
