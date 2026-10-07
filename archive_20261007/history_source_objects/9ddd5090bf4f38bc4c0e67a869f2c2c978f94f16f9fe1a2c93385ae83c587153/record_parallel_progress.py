"""Current root source/result review; no row-level publication."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runner import read,put,sha,now,snapshot
cp=ROOT/'model_execution/cpu_parallel';pub=read(cp/'actual_benchmark_public.json')
assert pub['status']=='ACTUAL64_X_ONLY_PARALLEL_GEOMETRY_PASS_NO_LEARNING'
assert all(v['bitwise_equal'] and v['max_abs_difference']==0 for v in pub['comparison'].values())
assert pub['targets_decoded'] is False and pub['BODY_updated'] is False
assert sha(cp/'actual_benchmark.py')==pub['benchmark_sha256']
assert sha(cp/'source_factory_parallel.py')==pub['adapter_sha256']
assert sha(cp/'parallel_geometry.py')==pub['geometry_sha256']
engineering=dict(status='ROOT_READ_SOURCE_SYNTHETIC_ACTUAL64_RAW_GEOMETRY_APPROVED',time=now(),
  source_files={n:sha(cp/n) for n in ('source_factory_parallel.py','parallel_geometry.py','actual_benchmark.py')},
  synthetic_report_sha256=sha(cp/'source_factory_result.json'),actual_public_sha256=sha(cp/'actual_benchmark_public.json'),
  actual_raw_bitwise=True,actual_vjp_and_full_training_speed_tested=False,
  warm_geometry_ratio=pub['warm_geometry_speed_ratio'],
  ratio_scope='Single raw64-X warmed geometry round under concurrent load; not full-fit/VJP/scientific gain.',
  live_D1_source_unchanged=True,actual_children_drained=True,
  worker_budget_mib=640,minimum_observed_ram_gib=pub['resources']['min_available_bytes']/2**30,
  thread_jvp_backend='Not approved: installed PyTorch module-global forward AD nesting; analytic response source is separately being implemented.',
  scientific_benefit_established=False)
put(ROOT/'reviews/CPU_PARALLEL_ACTUAL_ROOT_REVIEW.json',engineering)
put(ROOT/'reviews/FREEZE_RESOURCE_PROFILE_REPAIR.json',dict(time=now(),
  error='dict(**candidate, memory_estimate_gib=...) duplicated explicit candidate resource profile',
  fix='dict(candidate, ...) retains explicit reviewed profile; seed frozen explicitly and proposal/job pin checked.',
  tests=2,status='ROOT_REEXECUTED_PASS',scientific_result_invalidated=False,
  first_empty_controller='Exited naturally with no new jobs after freeze failed; subsequent exact own controller launched after corrected freeze.',
  altered_inflight_source=False))
live=snapshot();state=read(ROOT/'CURRENT_STATE.json')
state.update(time=now(),status='ACTIVE_PARALLEL_DREAM_WITH_D1_PENDING',formal_jobs_completed=live['counts']['completed'],
  formal_jobs_running=live['counts']['running'],actual_counts=live['model_selected_actual']['counts'],
  actual_controller_alive=live['model_selected_actual']['controller_alive'],execution_contract_tests=32,
  reviewed_family_events=len(read(ROOT/'REVIEW_LEDGER.json')),new_candidate_packages=0,new_official_score=None)
state['model_policy'].update(runtime_fixture_tests=10,new_formal_model_dispatch_occurred=True,
  policy_revision='policy_v2_model_authored',parallel_runtime_gate='reviews/MODEL_PARALLEL_RUNTIME_ROOT_REVIEW.json',
  partial_family_reward=False,full_paper_reproduction=False)
state['P3']=dict(status='complete_fixed_recipe_rejected',jobs=4,root_review='reviews/POWER_ALGEBRA_ROOT_RESULT_REVIEW.json',
  product_local_score_delta=[-.004299047072663598,0.],additive_local_score_delta=[-.004358857940673033,0.],
  root_feedback_sent_to_proposer=True,next_model_source='model_dream/next_after_power',next_training_started=False)
state['cpu_parallel']=engineering;state['cpu_parallel']['actual_benchmark_scope']='64 fit-X features only'
put(ROOT/'CURRENT_STATE.json',state)
plan=read(ROOT/'RESEARCH_PLAN.json');plan.update(latest_update_utc=now(),
  runtime_policy='Model-authored policy_v2 selects complete independent frozen families while D1 pending; current model-read complete P3 feedback requests new source. No static fallback.',
  latest_model_selected_source='model_dream/next_after_power',
  completed_parallel_family='reviews/POWER_ALGEBRA_ROOT_RESULT_REVIEW.json',
  runtime_source_gate='reviews/MODEL_PARALLEL_RUNTIME_ROOT_REVIEW.json',
  engineering_optimization='Source-bound process geometry actual64 parity and1.113x; analytic HEAD response next source, not active or score tested.')
put(ROOT/'RESEARCH_PLAN.json',plan)
with (ROOT/'SUPERVISOR.txt').open('a',encoding='utf-8') as f:
    f.write('\n更新2026-10-03：已接入独立模型policy_v2与dream_runtime/parallel_next，MODEL_PARALLEL_RUNTIME_ROOT_REVIEW独立绑定runner/adapter/runtime_gate/policy/replay；禁止失效后静态回退。历史replay()仅W1，不是v2并行回放；实际调用受限load_policy/invoke，完整family/fold/source与显式seed合同。正式P3四job实际model_dispatch已完成并root读所有results/curves，dev0小退、dev1零，reviews/POWER_ALGEBRA_ROOT_RESULT_REVIEW记一完整事件；固定配方STOP不扫seed/lr/channel/epoch。32执行合同通过。旧D1两臂仍在运行，不修改或重复启动；partial工程不进完整family奖励。提案模型已收到P3完整负反馈，在model_dream/next_after_power审历史/实现下一真实机制；须额外审另一Codex的目标相近表示历史，不重包装。source尚未freeze/实际训练。\nCPU优化：model_execution/cpu_parallel sourcefactory在57真教师/64fitX、无labels上完成逐位rawgeometry对照；单次暖并行24.856秒对serial27.676秒，仅1.113x该段收益，不是完整训练加速或泛化。两测试child已退出；不把syntheticVJP通过当actualVJP通过。新analytic_head工程源正在实现，等root亲读/合同/实际X与完整导数对照后单独冻结；不得改在训snapshot。ThreadPool直接JVP因PyTorch共享AD嵌套未批准。当前formal8完成0失败，无新候选。后续状态优先snapshot/真实报告。\n')
report='''钢铁2模型自主研究与CPU执行更新

当前已实际运行完8个正式本地任务，新增4个来自独立模型自己选择的幂函数交互研究。完整对照一个划分略退、另一个选原模型，已作为一个完整家族负反馈交给模型，不继续该配方种子/学习率/宽度或轮次扫描。内部选轮次出现正差没有变成外层收益，不夸大为候选。

正式运行器已允许独立家族并行，不再将所有新方向阻塞在慢D1之后。独立模型亲自改policy_v2；源码与完整对照/划分/种子经审核冻结，完成后才纳入反馈。历史顺序replay()不支持并行策略，当前受限load_policy/invoke接口支持；不是完整Dream-RSI/RRSI论文，也未证明分数收益。

D1实际完整隐式BODY与停止head梯度两学习臂仍运行，原冻结snapshot不改、不重复启动；冻结控制已完成选原函数。所有D1结果为内部selection/refit工程，仍无outer评分；不能将partial控制结果认作两学习臂失败。

CPU工程已在57真教师、64个合法fit-X上运行两进程对照，raw几何逐位相同。一次暖计算24.856秒对serial27.676秒，约降低10.2%该段耗时；并未测试完整训练加速或科学收益。下一步工程正在消除32方向的重复body计算，仍仅source实现。当前PyTorch的直接多线程JVP有共享嵌套状态，未擅自启用。

user授权充分空余CPU，无固定核数预留；实际每worker1线程，并按RAM至少5GiB动态调度。其他AI目录、进程、监督和Git不修改、不停止。数据仍为用户官方训练，原生目标吨/分钟；query目标不进入fit、teacher、轮次、校准。官方最佳96.5136仅归档。本轮没有新候选ZIP或新官方成绩。

新模型已读完整负反馈继续自主选新机制；当前下一源码在model_dream/next_after_power，尚未正式训练。实时已运行与完成状态看CURRENT_STATE、SNAPSHOT和实际报告，工程测试不当泛化证据。
'''
(ROOT/'CURRENT_REPORT.txt').write_text(report,'utf-8')
print(json.dumps({'formal_completed':state['formal_jobs_completed'],'actual_running':state['actual_counts']['running'],'public_cpu_review':'approved'}))
