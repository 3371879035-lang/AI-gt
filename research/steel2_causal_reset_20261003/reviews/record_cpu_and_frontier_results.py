"""Persist current real parallel activity and explicitly reviewed publication inputs."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runner import read,put,sha,now,snapshot
from dream_runtime.parallel_next.runtime_gate import validate,external_pending
from dream_runtime.parallel_next.adapter_v2 import Adapter
gate=validate(ROOT);adapter=Adapter(ROOT,ROOT/gate['policy_path'],gate['source_files'][gate['policy_path']]);prior=read(adapter.state_path,{})
used=sum(len(t.get('action',{}).get('select',[])) for t in prior.get('trace',[]))
response=adapter.tick({p.stem:read(p) for p in (ROOT/'status').glob('*.json')},max(0,12-used),external_pending_families=external_pending(ROOT))
put(ROOT/'runtime/MODEL_DISPATCH.json',dict(time=now(),**response))
live=snapshot();state=read(ROOT/'CURRENT_STATE.json');state.update(time=now(),formal_jobs_completed=live['counts']['completed'],formal_jobs_running=live['counts']['running'],actual_counts=live['model_selected_actual']['counts'],actual_controller_alive=live['model_selected_actual']['controller_alive'],reviewed_family_events=len(read(ROOT/'REVIEW_LEDGER.json')))
d1_finished=live['model_selected_actual']['counts']['completed']==3 and live['model_selected_actual']['counts']['running']==0
d1_note=('D1三actual臂已完成，按完整family root gate继续，不重启失败配方。' if d1_finished else 'D1有actual臂仍在运行，冻结源不改，不重复启动；partial不进完整family奖励。')
for key,name in [('P6','SLICE_COVARIANCE_ROOT_RESULT_REVIEW.json'),('P7','REGIME_RISK_ROOT_RESULT_REVIEW.json')]:
 event=read(ROOT/'reviews'/name)
 state[key]=dict(status='complete_fixed_recipe_rejected',jobs=4,root_review='reviews/'+name,treatment_delta=[r['treatment_delta_vs_W07'] for r in event['rows']],fresh_cold_bitwise_jobs=4,large_gain=False)
state['next_open_source']=dict(status='two_independent_feedback_models_designing_distinct_new_origins',sources=['model_dream/after_p6_feedback','model_dream/after_p7_feedback'],actual_training_started=False)
state['cpu_parallel'].update(analytic_head_status='ACTUAL_REAL_TEACHER_X_ONLY_GRADIENT_GATE_ROOT_REVIEWED',finite_probe_speedup=14.70770571069903,full_training_speedup_proven=False,live_D1_changed=False,cpu_continuously_saturated=False)
state['D1'].update(actual_training_arms=[a for a,v in live['model_selected_actual']['arms'].items() if v['status']=='running'],completed_actual_arms=[a for a,v in live['model_selected_actual']['arms'].items() if v['status']=='completed'])
put(ROOT/'CURRENT_STATE.json',state)
plan=read(ROOT/'RESEARCH_PLAN.json');plan.update(latest_update_utc=now(),latest_model_selected_source=['model_dream/after_p6_feedback','model_dream/after_p7_feedback'],completed_parallel_families=['reviews/'+n for n in ('POWER_ALGEBRA_ROOT_RESULT_REVIEW.json','VICINAL_ROOT_RESULT_REVIEW.json','HEREDITY_ROOT_RESULT_REVIEW.json','SLICE_COVARIANCE_ROOT_RESULT_REVIEW.json','REGIME_RISK_ROOT_RESULT_REVIEW.json')],engineering_optimization='Analytical BODY-once and HEAD derivative reuse on true57teacher/64fit-X: forward bitwise, preset numerical gradient tolerances passed. Finite synthetic-gradient phase146→9.926s, 14.7x; not fulltraining measured and not live D1 wired.')
put(ROOT/'RESEARCH_PLAN.json',plan)
with (ROOT/'SUPERVISOR.txt').open('a',encoding='utf-8') as f:
 f.write('\nP6/P7完整反馈和CPU加速证据继续以root review文件为准；后续新source/actual状态以当前snapshot和源gate为准。'+d1_note+'\n')
(ROOT/'CURRENT_REPORT.txt').write_text('''钢铁2：CPU并行与模型自主研究当前记录

起初本任务实际仅用约1.94/22逻辑核，过度串行是执行缺口。已实际接入模型whole-family动态并行；本轮P3至P7五个不同机制共20新正式训练任务，累计24completed、0failed。P6按当时RAM分两波各2任务，P7四任务同时完成；没有为了占CPU重跑失败参数。短任务完成会回落，目前未持续满载。

P3无收益；P4一折+0.0001256本地分、另一折零；P5一折−0.0283284、另一折零；P6学习后两折选回原函数，PCA内部改善但外层小退；P7重分工况梯度确实发生，一折−0.00731323，另一折零。所有完整family已root亲读实际source/results/selection-refitcurves并交给独立提案模型；P4/P5/P6/P7各四fresh冷加载逐位。不把工程PASS或微小控制差当候选。没有新官方收益/新候选ZIP。

这次已实测解决一项计算瓶颈：同一57教师重复求HEAD方向时改为BODY一次并复用。真实模型/64fit-X forward逐位，合成probe完整gradient通过事先固定数值门槛。有限full+stopped梯度段145.992秒→9.926秒，约14.7倍；完整训练加速尚未测，未改旧在训snapshot。增加线程并非单调更快，auto15线程平均只用2.473核。

当前D1以实时snapshot及完整family root gate为准。两独立gpt-6.1-sol提案模型根据P6/P7全反馈设计不同新函数/起点，后续实际状态以source/engineering gate为准；旧配方封禁，不预设有限菜单，也不声称完整DreamRSI/RRSI论文。后续预算按机制提供的信息价值分配，保持真实对照。

新增只本次钢铁2root；充分用空余CPU且每worker native线程1、保留5GiB，按实际他人占用动态启动，不改停其他AI/监督/Git。官方train与吨/分钟已绑定；query不fit/teacher/epoch/校准，官方96.5136只归档。自动监督2-dream继续，无固定截止。
''',encoding='utf-8')
extra=['reviews/approve_cpu_and_next_models.py','reviews/ANALYTIC_HEAD_ACTUAL_ROOT_REVIEW.json','reviews/REGIME_RISK_SOURCE_ROOT_REVIEW.json','reviews/SLICE_COVARIANCE_SOURCE_ROOT_REVIEW.json','reviews/approve_slice_source.py','reviews/SLICE_COVARIANCE_ROOT_ENGINEERING_REVIEW.json','reviews/SLICE_COVARIANCE_ROOT_RESULT_REVIEW.json','reviews/REGIME_RISK_ROOT_ENGINEERING_REVIEW.json','reviews/REGIME_RISK_ROOT_RESULT_REVIEW.json','reviews/approve_regime_actual.py','reviews/review_frontier_family.py','reviews/fresh_model_frontier_replay.py','reviews/record_cpu_and_frontier_results.py','model_execution/cpu_parallel/analytic_head/actual_benchmark/benchmark.py','model_execution/cpu_parallel/analytic_head/actual_benchmark/PUBLIC_REPORT.json']
for folder,names in [('after_heredity_feedback',['sliced_covariance.py','audit_history.py','test_synthetic.py','SYNTHETIC_REPORT.json','PROPOSAL.json','HISTORY_AUDIT.json','SOURCE_MANIFEST.json','FORMAL_FREEZE.json','actual_engineering/run.py','actual_engineering/COMPACT.json']),('parallel_second_after_p5',['regime_risk.py','synthetic_contracts.py','SYNTHETIC_REPORT.json','PROPOSAL.json','HISTORY_BINDINGS.json','SOURCE_MANIFEST.json','FORMAL_FREEZE.json','actual_engineering/BUDGET_AMENDMENT.json','actual_engineering/run.py','actual_engineering/COMPACT.json','actual_engineering/RESULT_NOTE.json'])]:
 for name in names:extra.append('model_dream/'+folder+'/'+name)
approved={i['path']:i for i in read(ROOT/'PUBLICATION_APPROVED_SOURCE_FILES.json',[])}
for name in extra:
 if not (ROOT/name).is_file():raise FileNotFoundError(name)
 approved[name]=dict(path=name,sha256=sha(ROOT/name))
put(ROOT/'PUBLICATION_APPROVED_SOURCE_FILES.json',list(approved.values()))
print(json.dumps(dict(status='current24_evidence_recorded',counts=live['counts'],actual=live['model_selected_actual']['counts'],approvedfiles=len(approved))))
