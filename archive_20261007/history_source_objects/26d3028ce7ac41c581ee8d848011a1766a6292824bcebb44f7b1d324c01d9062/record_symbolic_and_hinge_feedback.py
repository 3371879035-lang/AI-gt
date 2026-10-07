"""Persist reviewed actual results and scope independent next model work."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runner import read,put,sha,now
from monitor_open_frontiers import snapshot
v=snapshot();s=read(ROOT/'CURRENT_STATE.json');s['time']=now()
for name,review in (
 ('adaptive_hinge','ADAPTIVE_HINGE_ROOT_ENGINEERING_RESULT_REVIEW.json'),
 ('symbolic_topology','SYMBOLIC_TOPOLOGY_ROOT_ENGINEERING_RESULT_REVIEW.json')):
 d=read(ROOT/'reviews'/review)
 assert d['complete_internal_pair'] and not d['candidate'] and not d['outer_scored']
 s[name]=dict(status='completed_root_reviewed_internal_pair_fixed_recipe_stop',root_review='reviews/'+review,review_sha256=sha(ROOT/'reviews'/review),candidate=False,outer_scored=False,formal_reward=False)
s['active_proposal_models']=['model_dream/after_hinge_broader_search','model_dream/after_symbolic_topology_feedback']
s['next_model_authored_hypotheses']['after_leaf_competition_feedback']='Actual conditional hinge4fit/106transitions/1018LPs reviewed. Matched9/12/25 mechanism gains within weak cold function; selected7.77044 versus8.88689min still worse parent4.98994. Local recipe stopped; model reasoned local stop reviewed. Broader independent search remains active.'
s['next_model_authored_hypotheses']['after_privileged_distillation_feedback']='Symbolic topology actual768candidates/9216IRLS updates completed/root reviewed. Equal first population; final evolution9.22321 versusrandom9.70194min, parent4.98994; both select0. Full learned cold separately verified. Fixed recipe stopped; next independent feedback choice in after_symbolic_topology_feedback, still SOURCE/proposal until separately gated.'
s['actual_jobs_running_at_update']=sum(x['verified_launcher_alive'] for x in v['actual_engineering'].values())
s['resources']=dict(time=v['time'],available_gib=v['available_gib'],used_cpu_cores=v['all_machine_used_cores'],logical_cores=v['logical_cores'],memory_reserve_gib=5,threads_per_worker=1,foreign_processes_untouched=True)
put(ROOT/'CURRENT_STATE.json',s)
p=read(ROOT/'RESEARCH_PLAN.json');p['latest_update_utc']=now();p['latest_model_selected_source']=s['active_proposal_models'];p['current_internal_frontiers']='All actual pilots completed/root reviewed; no new candidate. Two independent proposers read full paired feedback and author next representation/supervision/origin SOURCE. Root allows justified unknown-benefit finite causal pilots; no category-keyword veto and no failed parameter rescue. Actual training requires separate source/helper gate.';put(ROOT/'RESEARCH_PLAN.json',p)
t='最新覆盖 '+now()+': 自适应hinge完整4fit/106结构转换/1018certifiedLP全部root审；匹配9/12/25条件交互改善弱加性，选7.77044vs8.88689分钟仍不及W074.98994。该局部路线由模型自主reasonedSTOP，root验65绑定/110曲线行/13证据合同；总研究继续，模型正在after_hinge_broader_search独立广搜新表示/监督/起点，不以类别词拒合理未知机制。symbolic topology实际两臂768candidatefits/9216IRLSupdates+768initialridge solves完整24generation，firstpopulation相同、evolution190crossover/178mutation真实发生，finalfit9.01611vsrandom9.73499、inner9.22321vs9.70194，两选parent0，fixedSTOP。fulllearned与selectedanchor分别actualcold，root零新fit/X-only核finite及Timefloor0；内部ASTclip64发生比例未测，不宣称全局最优或收敛。rootreviews/compactcurves/postfitdomain完整留证。另一个模型在after_symbolic_topology_feedback自主读全反馈选下一机制。所有actual自然退出，不重启旧source；两模型新源码仍待门槛，未当在训/收益。32formal全完成root审、无新ZIP/官方收益。'
with (ROOT/'SUPERVISOR.txt').open('a',encoding='utf8') as f:f.write('\n'+t+'\n')
(ROOT/'CURRENT_REPORT.txt').write_text('钢铁2当前状态 '+now()+'\n\n'+t+'\n\nCPU准入20/22逻辑核、native1、保留5GiB；短actual结束后CPU回落。当前数值训练0，两个独立提案模型自主研究并写源码，不能说持续满20核。下一source完整历史/工程/label边界root审后独立冻结。全部新增仅本root，其他AI目录进程监督Git不改停。官方96.5136仅归档，所有dev复用；internal不是outer/official。\n','utf8')
entries={e['path']:e for e in read(ROOT/'PUBLICATION_APPROVED_SOURCE_FILES.json')}
names=['reviews/monitor_open_frontiers.py','reviews/review_adaptive_hinge_actual.py','reviews/ADAPTIVE_HINGE_ROOT_ENGINEERING_RESULT_REVIEW.json','reviews/ADAPTIVE_HINGE_FEEDBACK_DECISION_ROOT_REVIEW.json','reviews/launch_symbolic_topology_actual.py','reviews/SYMBOLIC_TOPOLOGY_SOURCE_ROOT_REVIEW.json','reviews/SYMBOLIC_TOPOLOGY_INDEPENDENT_SOURCE_REVIEW.json','reviews/review_symbolic_topology_actual.py','reviews/SYMBOLIC_TOPOLOGY_ROOT_ENGINEERING_RESULT_REVIEW.json','reviews/SYMBOLIC_TOPOLOGY_POSTFIT_DOMAINS.json','reviews/SYMBOLIC_TOPOLOGY_COMPACT_CURVES.json','reviews/record_symbolic_and_hinge_feedback.py']
names+=['model_dream/after_leaf_competition_feedback/actual_engineering/COMPACT/PAIRED.json']
names+=['model_dream/after_privileged_distillation_feedback/'+n for n in ('main.py','test_synthetic.py','PROPOSAL.json','SYNTHETIC_REPORT.json','HISTORY_BINDINGS.json','PRIMARY_SOURCE_RECEIPT.json','actual_engineering/run.py','actual_engineering/COMPACT.json')]
names+=['model_dream/after_adaptive_hinge_feedback/'+n for n in ('audit_decision.py','PROPOSAL.json','CONTRACT_REPORT.json')]
for n in names:entries[n]=dict(path=n,sha256=sha(ROOT/n))
put(ROOT/'PUBLICATION_APPROVED_SOURCE_FILES.json',list(entries.values()))
print(dict(time=s['time'],actual_running=s['actual_jobs_running_at_update'],active_model_sources=s['active_proposal_models'],approved_files=len(entries),new_candidate=False))
