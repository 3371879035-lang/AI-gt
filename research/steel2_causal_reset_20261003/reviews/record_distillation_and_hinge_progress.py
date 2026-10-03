"""Save root-reviewed feedback and live, explicitly scoped frontier state."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runner import read,put,sha,now
from monitor_open_frontiers import snapshot
v=snapshot();state=read(ROOT/'CURRENT_STATE.json');state['time']=now()
state['privileged_distillation']=dict(status='completed_root_reviewed_internal_pair_fixed_recipe_stop',root_review='reviews/PRIVILEGED_DISTILLATION_ROOT_ENGINEERING_RESULT_REVIEW.json',actual_native_fits=8,actual_boost_stages=640,selected_epoch_both=0,candidate=False,outer_scored=False)
state['adaptive_hinge']=dict(status=v['actual_engineering']['adaptive_hinge']['status'],source_gate='reviews/ADAPTIVE_HINGE_SOURCE_ROOT_REVIEW.json',runtime_record='runtime/adaptive_hinge_ACTUAL_PROCESS.json',root_result_review_pending=True,outer_scored=False,candidate=False)
state['active_proposal_models']=['model_dream/after_privileged_distillation_feedback']
state['next_model_authored_hypotheses']['after_forest_cascade_feedback']='Complete actual distillation pair rootreviewed: fit-only privilege gave no student gain; fixed recipe STOP; complete feedback returned to independent model'
state['next_model_authored_hypotheses']['after_leaf_competition_feedback']='SOURCE and independent reviews passed; adaptive conditional hinge additive/interaction actual internal paired pilot launched; current live state in monitor'
state['next_model_authored_hypotheses']['after_privileged_distillation_feedback']='Independent model absorbing complete distillation result and primary-source/history feedback; next hypothesis remains unknown'
state['actual_jobs_running_at_update']=sum(x['verified_launcher_alive'] for x in v['actual_engineering'].values())
state['resources']=dict(time=v['time'],available_gib=v['available_gib'],used_cpu_cores=v['all_machine_used_cores'],logical_cores=v['logical_cores'],memory_reserve_gib=5,threads_per_worker=1,foreign_processes_untouched=True)
put(ROOT/'CURRENT_STATE.json',state)
plan=read(ROOT/'RESEARCH_PLAN.json');plan['latest_update_utc']=now();plan['latest_model_selected_source']=['model_dream/after_privileged_distillation_feedback','model_dream/after_leaf_competition_feedback'];plan['current_internal_frontiers']='Privileged fit-Iron distillation complete/rootreviewed negative; fixed recipe STOP, new independent choice pending. Adaptive MARS-inspired conditional hinge dictionary paired dev0 actual pilot launched; inspect monitor/reports before claiming result. No new formal reward or ZIP.';put(ROOT/'RESEARCH_PLAN.json',plan)
text='最新进度 '+now()+': fit-only privilegedIron蒸馏两臂实际8nativefits/640stages全部完成；root亲读两81曲线/ownfit诊断/独立cold，额外监督teacher9.68935→9.65832分钟但student在80个同prefix全部更差，最佳10.90477 vs10.83889分钟，匹配父4.98994，两选0。当前pilotSTOP，非所有蒸馏/噪声下界/已收敛证明，完整反馈已交独立模型，next after_privileged_distillation_feedback仍未知源码提案。另一模型自主自适应MARS hinge-product已root完整源/历史/38synthetic/5numeric及独立源review审阅，actual两臂selection→ownrefit已启动；当前状态先monitor，不能把source/工程PASS称收益。每fit349LP上限/engineer4fit1396LP，fit-only生长删枝，outer NaN；非完整作者法，serving floor和容量/搜索量不同测量。未完成不重启、不改snapshot，不因无新结果判失败。'
with (ROOT/'SUPERVISOR.txt').open('a',encoding='utf8') as f:f.write('\n'+text+'\n')
(ROOT/'CURRENT_REPORT.txt').write_text('钢铁2当前状态 '+now()+'\n\n32正式completed/0failed全部root审。无新候选或官方收益，官方96.5136仅归档。\n\n'+text+'\n\n20/22逻辑核全机资源准入、native1、5GiB保留；短任务结束CPU回落不是停工。其他AI目录/进程/Git未改停。数值预测网络不自行联网；独立gpt-6.1-sol提案模型亲读反馈并选择新源码，root审边界。实时runtime/OPEN_FRONTIERS_SNAPSHOT.json及source/resultreviews为准。\n','utf8')
entries={e['path']:e for e in read(ROOT/'PUBLICATION_APPROVED_SOURCE_FILES.json')}
names=['reviews/launch_privileged_distillation_actual.py','reviews/PRIVILEGED_DISTILLATION_SOURCE_ROOT_REVIEW.json','reviews/PRIVILEGED_DISTILLATION_INDEPENDENT_SOURCE_REVIEW.json','reviews/review_privileged_distillation_actual.py','reviews/PRIVILEGED_DISTILLATION_ROOT_ENGINEERING_RESULT_REVIEW.json','reviews/launch_adaptive_hinge_actual.py','reviews/ADAPTIVE_HINGE_SOURCE_ROOT_REVIEW.json','reviews/ADAPTIVE_HINGE_INDEPENDENT_SOURCE_REVIEW.json','reviews/monitor_open_frontiers.py','reviews/record_distillation_and_hinge_progress.py']
A='model_dream/after_forest_cascade_feedback/'
names += [A+n for n in ['main.py','test_synthetic.py','PROPOSAL.json','SYNTHETIC_REPORT.json','HISTORY_BINDING_AGGREGATE.json','actual_engineering/run.py','actual_engineering/COMPACT.json']]
B='model_dream/after_leaf_competition_feedback/'
names += [B+n for n in ['adaptive_hinge.py','synthetic_contracts.py','numeric_contracts.py','PROPOSAL.json','SYNTHETIC_REPORT.json','NUMERIC_REPORT.json','HISTORY_BINDINGS.json','actual_engineering/SOURCE/common.py','actual_engineering/SOURCE/launch.py','actual_engineering/SOURCE/worker.py','actual_engineering/SOURCE_CHECKS.json']]
for n in names:entries[n]=dict(path=n,sha256=sha(ROOT/n))
put(ROOT/'PUBLICATION_APPROVED_SOURCE_FILES.json',list(entries.values()))
print(dict(time=now(),status=state['adaptive_hinge']['status'],approved_files=len(entries),new_candidate=False))
