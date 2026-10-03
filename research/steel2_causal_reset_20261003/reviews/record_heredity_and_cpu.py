"""Persist new personally reviewed evidence without touching foreign work."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runner import read,put,sha,now,snapshot
from dream_runtime.parallel_next.runtime_gate import validate,external_pending
from dream_runtime.parallel_next.adapter_v2 import Adapter
arm='full_implicit_body';folder=ROOT/'model_execution/actual_d1'/arm
raw=read(folder/'ACTUAL_REPORT.json');audit_path=ROOT/'reviews/D1_full_implicit_readonly/REVIEW.json';audit=read(audit_path)
assert sha(audit_path)=='d0cf4bda8b29f4fd3cbe6246bc6c8dfe26405dfd79688b19826f6ca19770b87f'
assert sha(folder/'ACTUAL_REPORT.json')=='22ef8318ce8b43a857f3642ebe7f209b33a8c7af40e9a6f1aac4ee82229a8148'
assert not audit['issues'] and not raw['outer_targets_decoded'] and not raw['outer_scored']
for n,h in raw['source_files'].items():assert sha(Path(raw['process']['source_path'])/n)==h
review=dict(status='ROOT_REVIEWED_PARTIAL_ENGINEERING_LEARNING_ARM_ONLY',time=now(),arm=arm,
 actual_report_sha256=sha(folder/'ACTUAL_REPORT.json'),source_files=raw['source_files'],
 actual_protocol_sha256=raw['protocol_sha256'],root_read_complete_actual_selection_refit_and_certificates=True,
 independent_readonly_sha256=sha(audit_path),selected_settings=raw['selected_settings'],
 selected_inner_candidates=[x for x in raw['selection_curves'] if 'selection_candidate' in x],
 actual_accepted_body_updates=2,proposed_opportunities=3,
 acceptance='Two exact cross-risk decreases accepted; third lower cross-risk rejected because serving max movement0.0239016 exceeds fixed0.02.',
 exact_certificates=7,smooth_adjoint_certificates=6,all_certificates_pass=True,
 zero_refit_skips_body_head=True,cold_selected_and_fixture_bitwise=True,
 extra_fixture_synthetic_not_selected_learning=True,
 root_causal_conclusion='Actual BODY learning improved fitting cross risk but worsened every offered inner candidate; selected originalzero. This arm has no selected-model benefit.',
 whole_family_complete=False,policy_reward_emitted=False,outer_scored=False,partial_not_final_other_arm_failure=True,
 elapsed_seconds=raw['seconds'],resources=raw['resources'],candidate=False)
put(ROOT/'reviews/D1_full_implicit_body_ROOT_REVIEW.json',review)
ledger_path=ROOT/'model_execution/ENGINEERING_REVIEW_LEDGER.json';ledger=read(ledger_path,[])
event_id='D1_full_implicit_body_partial_engineering'
if not any(x['event_id']==event_id for x in ledger):
 ledger.append(dict(event_id=event_id,arm=arm,actual_report_sha256=review['actual_report_sha256'],root_review_sha256=sha(ROOT/'reviews/D1_full_implicit_body_ROOT_REVIEW.json'),family_complete=False,policy_reward_emitted=False,time=now()));put(ledger_path,ledger)
g=validate(ROOT);adapter=Adapter(ROOT,ROOT/g['policy_path'],g['source_files'][g['policy_path']]);prior=read(adapter.state_path,{})
used=sum(len(x.get('action',{}).get('select',[])) for x in prior.get('trace',[]))
response=adapter.tick({p.stem:read(p) for p in (ROOT/'status').glob('*.json')},max(0,12-used),external_pending_families=external_pending(ROOT));put(ROOT/'runtime/MODEL_DISPATCH.json',dict(time=now(),**response))
live=snapshot();state=read(ROOT/'CURRENT_STATE.json');state.update(time=now(),formal_jobs_completed=live['counts']['completed'],formal_jobs_running=live['counts']['running'],actual_counts=live['model_selected_actual']['counts'],actual_controller_alive=live['model_selected_actual']['controller_alive'],reviewed_family_events=len(read(ROOT/'REVIEW_LEDGER.json')))
state['P5']=dict(status='complete_fixed_recipe_rejected',jobs=4,root_review='reviews/HEREDITY_ROOT_RESULT_REVIEW.json',heredity_local_delta=[-.028328448442479726,0.],control_local_delta=[-.029649538665296404,0.],fresh_cold_bitwise_jobs=4,large_gain=False)
state['next_open_source']=dict(source='model_dream/after_heredity_feedback',status='independent_model_reading_actual_feedback_and_designing',formal_training_started=False)
state['cpu_parallel']['analytic_head_status']='ROOT_SOURCE_GATE_APPROVED_ACTUAL_X_ONLY_BENCHMARK_RUNNING'
state['D1'].update(actual_training_arms=[a for a,v in live['model_selected_actual']['arms'].items() if v['status']=='running'],completed_actual_arms=[a for a,v in live['model_selected_actual']['arms'].items() if v['status']=='completed'])
put(ROOT/'CURRENT_STATE.json',state)
plan=read(ROOT/'RESEARCH_PLAN.json');plan.update(latest_update_utc=now(),latest_model_selected_source='model_dream/after_heredity_feedback',completed_parallel_families=['reviews/POWER_ALGEBRA_ROOT_RESULT_REVIEW.json','reviews/VICINAL_ROOT_RESULT_REVIEW.json','reviews/HEREDITY_ROOT_RESULT_REVIEW.json'],engineering_optimization='Analytic HEAD/body-once/thread source root-reviewed; bounded actual57 teacher/64fit-X benchmark running, not livewired or actualspeedproven yet.')
put(ROOT/'RESEARCH_PLAN.json',plan)
with (ROOT/'SUPERVISOR.txt').open('a',encoding='utf-8') as f:
 f.write('\n最新覆盖：P5四正式任务真实并行完成，root亲读全部selection/refit曲线和result、四fresh冷加载逐位一致。当前累计16formal completed/0failed。Heredity对W07 dev0-0.02832844844/dev1零，对同图control仅+0.00132109022/零；固定配方STOP，reviews/HEREDITY_ROOT_RESULT_REVIEW为完整family反馈。独立提案模型正在after_heredity_feedback根据该真实反馈自行选择不同起点/表示/监督，可有依据并行最多两真机制；未source/gate完成不可叫训练。\nD1 fullimplicit已完成、root亲读实际全曲线/cert与独立只读report，真实两acceptedBODY但所有inner输zero，选择zero并ownrefit跳BODY/HEAD；第三因trust而拒，不是solver故障。reviews/D1_full_implicit_body_ROOT_REVIEW仅partial，不进family reward。stopped以实际snapshot为准，不能因前两臂已完自动判全家失败/重启。\nAnalytic HEAD/bodyonce源码和synthetic已root亲读、门槛固定于reviews/ANALYTIC_HEAD_SOURCE_ROOT_REVIEW。d1_cpu_parallel_engineering正只用真57teacher/64fit-X执行golden/serialanalytic/thread4/thread8/auto、固定合成cotangent及合成probe targets完整mixedgradient基准。官方目标未解码；forward须逐位，grad先验relativeL2<=1e-5+tensor16eps，不准失败后放宽；不同float32反传聚合舍入需如实。尚未root审actual report，不接入旧D1。原2-dream继续，无固定截止；其他AI不触碰，保留5GiB。\n')
(ROOT/'CURRENT_REPORT.txt').write_text('''钢铁2 CPU并行与模型自主研究实时记录

起初本任务只使用约1.94/22逻辑核，任务排队太串行是实际执行缺口。已接入模型自主whole-family并行调度，本轮新增P3/P4/P5三个不同结构共12个正式训练任务，累计16completed、0failed；每批四任务实际并行，旧D1另独立运行。短任务完成后CPU会回落，尚未持续满载，不能把其他AI占用算自己的成果。

P3无收益；P4一折+0.0001256本地分、另一折选回原函数；P5一折-0.0283284、另一折零。已亲读所有正式selection/refit曲线，P4/P5各四fresh冷加载逐位一致。固定失败配方停止，实际完整负反馈交给独立模型设计实质新机制，不用seed/lr/rank轮换填CPU。当前没有新候选ZIP或官方成绩。

D1 fullimplicit真实接受两次BODY更新，降低fit cross风险，但innerMAE5.08433原父到5.58280/5.61365反而升；选择zero并refit跳body/head。该arm完成且root审阅，另一stopped臂仍以实时snapshot为准，partial不冒充全family反馈。完整目标/服务边界及cold证据已留证。

CPU加速已从只做合成合同进入真57teacher/64fit-X基准：分析式HEAD复用前网络，并按空余CPU/RAM动态4/8/auto线程。当前在真实工程验证，未接入在训源码。原两进程基准仅raw几何1.113x单次改善；新加速实际倍率和完整gradient一致性仍待root亲读。不能将synthetic约21x称真模型加速。

所有新内容仅本次钢铁2目录，充分使用空余CPU且native worker线程1、至少5GiB内存；不暂停修改别人的进程/监督/Git。官方train、吨/分钟，query目标不进fit/teacher/epoch/校准，官方96.5136只归档。自动监督2-dream继续。
''',encoding='utf-8')
extra=['reviews/approve_parallel_next.py','reviews/ANALYTIC_HEAD_SOURCE_ROOT_REVIEW.json','reviews/HEREDITY_ROOT_ENGINEERING_REVIEW.json','reviews/HEREDITY_ROOT_RESULT_REVIEW.json','reviews/fresh_heredity_replay.py','reviews/review_heredity_results.py','reviews/record_heredity_and_cpu.py','reviews/D1_full_implicit_body_ROOT_REVIEW.json','reviews/D1_full_implicit_readonly/REVIEW.json','model_dream/independent_frontier/next_open_source/heredity.py','model_dream/independent_frontier/next_open_source/PROPOSAL.json','model_dream/independent_frontier/next_open_source/HISTORY_AUDIT.json','model_dream/independent_frontier/next_open_source/test_synthetic.py','model_dream/independent_frontier/next_open_source/actual_engineering/run.py','model_dream/independent_frontier/next_open_source/actual_engineering/COMPACT.json','model_execution/cpu_parallel/analytic_head/analytic_geometry.py','model_execution/cpu_parallel/analytic_head/thread_geometry.py','model_execution/cpu_parallel/analytic_head/test_analytic.py','model_execution/cpu_parallel/analytic_head/DEPENDENCY_HASHES.json','model_execution/cpu_parallel/analytic_head/SOURCE_FILE_HASHES.json']
approved={i['path']:i for i in read(ROOT/'PUBLICATION_APPROVED_SOURCE_FILES.json',[])}
for name in extra:approved[name]=dict(path=name,sha256=sha(ROOT/name))
put(ROOT/'PUBLICATION_APPROVED_SOURCE_FILES.json',list(approved.values()))
print(json.dumps(dict(status='current16_evidence_recorded',counts=live['counts'],actual=live['model_selected_actual']['counts'],approvedfiles=len(approved))))
