"""Compact current state and explicit personally read publication whitelist."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runner import read,put,sha,now,snapshot
from dream_runtime.parallel_next.runtime_gate import validate,external_pending
from dream_runtime.parallel_next.adapter_v2 import Adapter
gate=validate(ROOT);adapter=Adapter(ROOT,ROOT/gate['policy_path'],gate['source_files'][gate['policy_path']])
prior=read(adapter.state_path,{})
used=sum(len(x.get('action',{}).get('select',[])) for x in prior.get('trace',[]))
response=adapter.tick({p.stem:read(p) for p in (ROOT/'status').glob('*.json')},max(0,12-used),external_pending_families=external_pending(ROOT))
put(ROOT/'runtime/MODEL_DISPATCH.json',dict(time=now(),**response))
live=snapshot();state=read(ROOT/'CURRENT_STATE.json')
state.update(time=now(),formal_jobs_completed=live['counts']['completed'],formal_jobs_running=live['counts']['running'],
    actual_counts=live['model_selected_actual']['counts'],actual_controller_alive=live['model_selected_actual']['controller_alive'],
    reviewed_family_events=len(read(ROOT/'REVIEW_LEDGER.json')))
state['P4']=dict(status='complete_fixed_recipe_rejected',jobs=4,root_review='reviews/VICINAL_ROOT_RESULT_REVIEW.json',
    midpoint_local_score_delta=[.00012560592733734666,0.],endpoint_local_score_delta=[-.0016502435846774688,0.],
    fresh_process_replay_jobs=4,large_gain_established=False)
state['next_open_source']=dict(family='MODEL_DREAM_P5_MAIN_ELIGIBILITY_PAIR_TOPOLOGY',
    source='model_dream/independent_frontier/next_open_source',actual_engineering_in_progress=True,
    formal_freeze=False,benefit_unknown=True)
state['cpu_parallel']['analytic_head_status']='SOURCE_AND_SYNTHETIC_IN_PROGRESS_NO_ACTUAL_SOURCE_GATE_YET'
put(ROOT/'CURRENT_STATE.json',state)
plan=read(ROOT/'RESEARCH_PLAN.json');plan.update(latest_update_utc=now(),
    latest_model_selected_source=state['next_open_source']['source'],completed_parallel_families=['reviews/POWER_ALGEBRA_ROOT_RESULT_REVIEW.json','reviews/VICINAL_ROOT_RESULT_REVIEW.json'],
    runtime_policy='Model v2 selects whole independent fresh families while D1 pending; two completed paired families are real feedback. No static fallback.')
put(ROOT/'RESEARCH_PLAN.json',plan)
with (ROOT/'SUPERVISOR.txt').open('a',encoding='utf-8') as f:
    f.write('\n更新2026-10-03后续：P4由独立反馈模型选择单次固定四job因果对照，4job实际同批并行且全部完成，12正式completed/0failed。root已亲读完整source和selection/refit曲线，四fresh冷加载逐位一致。midpoint dev0对同foldW07+0.000125605927、对endpoint+0.001775849512；dev1二者选0，按模型原两fold门槛拒固定配方，不夸大大收益，也不说内部负就全外层负。reviews/VICINAL_ROOT_RESULT_REVIEW已作为完整family事件。主真实endpoint physical风险与serving一致；辅助derived midpoint residual只是声明的regularizer，schema correction留证、数值不改。\nP5 independent_frontier/next_open_source/heredity.py实际独立模型新源：显式纯pair残差的主字段资格约束边 vs独立边同图；非旧全输入fieldgate/CP重命名。root已亲读source/proposal/10synthetic及六旧completed绑定，power_algebra_source_review正在owned actual_engineering只做一dev0两臂selection-ownrefit/outerNaN/fresh冷加载和RAM测量，未formal freeze，效果未知。完成root读实际曲线再冻结，不重复唤醒在工作代理。旧D1两个actual臂仍运行，source不改/不重复启动。\nCPU analytic_head仍仅source/synthetic；forward可逐位，bodyonce改变float32反传聚合导致小VJP舍入差，报告保留，不能叫gradient逐位或已科学gate。待root亲读实际source/contracts，再授权一次fit-X-only64及完整mixed-gradient基准，绝不改在训snapshot。当前CPU未持续满载，不能把其他AICPU算成自己的成果。\n')
(ROOT/'CURRENT_REPORT.txt').write_text('''钢铁2 CPU并行与模型自主研究实时记录

本任务起初只使用约1.94个逻辑核（机器22逻辑核）。这是任务排得过于串行以及D1逐专家重复计算造成的实际执行缺口，不能用整机含其他AI的占用替代本任务占用。

已实际完成两套独立模型选择的结构对照共8个新增正式任务，当前累计12正式completed、0failed。最新P4的4个worker同批并行，原D1两慢臂同时在训。P3无收益；P4一fold仅+0.0001256本地分，另一fold选原函数，按提案模型预先两fold门槛停固定配方。P4内选负方向与外层小正方向不混淆；四fresh冷加载逐位一致。没有新官方成绩或候选ZIP。

独立模型已产生第三条真实新结构P5：用主字段资格约束显式交互边，控制是同图独立交互边。现在只进行一dev0两臂真实工程，正式四job尚未冻结。效果未知；root读实际反馈再排队，避免将source写作叫训练。

CPU工程真实57专家/64fit-X两进程raw几何逐位相同，暖耗时24.856秒对27.676秒，约10.2%降低该段时间，仅单次有限基准。新分析式head复用body工程仍在source/synthetic阶段，float32反传聚合有小舍入差；没有授权改在训snapshot，也没有完整训练加速或分数收益证明。

独立模型亲自写policy_v2和新假说，root审边界与执行后才冻结。全family控制/fold完成才给反馈，不把partialD1当负。不是完整Dream-RSI/RRSI论文，反馈调度未来分数收益尚未证明。

用户允许充分空余CPU、无固定核数预留；每worker1 native线程，实时至少留5GiB，其他AI进程/目录/监督/Git均不改停。官方训练数据，native吨/分钟；query目标不进fit/teacher/epoch/校准，官方96.5136仅归档。当前仍没有突破证据。
''',encoding='utf-8')
# No broad walk: only files whose complete source/content root actually read.
extra=[
'experiment_worker_v3.py','test_freeze_contracts.py',
'dream_runtime/parallel_next/adapter_v2.py','dream_runtime/parallel_next/runtime_gate.py','dream_runtime/parallel_next/test_adapter_v2.py','dream_runtime/parallel_next/SMOKE_REPORT_V2.json','dream_runtime/parallel_next/INTEGRATION_READY.json',
'model_dream/parallel_next/policy_v2.py','model_dream/parallel_next/power_algebra.py','model_dream/parallel_next/CAUSAL_PROPOSAL.json','model_dream/parallel_next/actual_engineering/COMPACT.json',
'model_dream/next_after_power/local_vicinal.py','model_dream/next_after_power/contracts_and_proposal.py','model_dream/next_after_power/CAUSAL_PROPOSAL.json','model_dream/next_after_power/actual_engineering/run.py','model_dream/next_after_power/actual_engineering/COMPACT.json','model_dream/next_after_power/actual_engineering/dependencies/ordinal_geometry.py',
'model_dream/after_vicinal_feedback/DECISION.json',
'model_dream/independent_frontier/frontier_decision.py','model_dream/independent_frontier/test_decision.py','model_dream/independent_frontier/BOUNDED_STOP_AUDIT.json',
'model_execution/cpu_parallel/source_factory_parallel.py','model_execution/cpu_parallel/parallel_geometry.py','model_execution/cpu_parallel/actual_benchmark.py','model_execution/cpu_parallel/actual_benchmark_public.json','model_execution/cpu_parallel/source_factory_result.json',
'reviews/approve_parallel_runtime.py','reviews/freeze_power_algebra.py','reviews/review_power_results.py','reviews/record_parallel_progress.py','reviews/freeze_vicinal.py','reviews/fresh_vicinal_replay.py','reviews/review_vicinal_results.py',
'reviews/MODEL_PARALLEL_RUNTIME_ROOT_REVIEW.json','reviews/POWER_ALGEBRA_ROOT_ENGINEERING_REVIEW.json','reviews/POWER_ALGEBRA_ROOT_RESULT_REVIEW.json','reviews/CPU_PARALLEL_GAP_OBSERVATION.json','reviews/CPU_PARALLEL_ACTUAL_ROOT_REVIEW.json','reviews/FREEZE_RESOURCE_PROFILE_REPAIR.json',
'reviews/VICINAL_ROOT_ENGINEERING_REVIEW.json','reviews/VICINAL_ROOT_RESULT_REVIEW.json','reviews/VICINAL_FEEDBACK_SCOPE_CORRECTION.json',
'reviews/record_cpu_parallel_followup.py']
approved={i['path']:i for i in read(ROOT/'PUBLICATION_APPROVED_SOURCE_FILES.json',[])}
for name in extra:
    p=ROOT/name
    if not p.is_file():raise FileNotFoundError('Root-approved path absent: '+name)
    approved[name]=dict(path=name,sha256=sha(p))
put(ROOT/'PUBLICATION_APPROVED_SOURCE_FILES.json',list(approved.values()))
print(json.dumps(dict(status='compact_record_and_reviewed_whitelist_saved',completed=live['counts']['completed'],actual_running=live['model_selected_actual']['counts']['running'],files=len(approved))))
