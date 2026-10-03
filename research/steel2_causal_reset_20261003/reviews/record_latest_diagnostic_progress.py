"""Root-reviewed source/results, separate proposal and exact existing diagnostic ticket."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'reviews'))
from runner import read,put,sha,now
from monitor_open_frontiers import snapshot

def main():
    audit=ROOT/'model_dream/deepseek_learning_audit'
    bindings=read(audit/'EVIDENCE_BINDINGS.json');foreign=[z for z in bindings if not str(z['path']).startswith(str(ROOT))]
    changed=[z['path'] for z in foreign if not Path(z['path']).is_file() or sha(Path(z['path']))!=z['sha256']]
    put(ROOT/'reviews/DEEPSEEK_CLOUD_LEARNING_ROOT_REVIEW.json',dict(status='ROOT_READ_REPORT_FOCUSED_SOURCE_AND_BINDINGS',time=now(),
        report_sha256=sha(audit/'REPORT.md'),audit_helper_sha256=sha(audit/'audit.py'),bindings_sha256=sha(audit/'EVIDENCE_BINDINGS.json'),
        total_agent_bound_files=len(bindings),foreign_files_rechecked=len(foreign),foreign_changed_since_snapshot=changed,
        root_scope='Full report and audit.py; focused evaluate/holdout/crossover/surrogate/deploy/KAN/masked graphs read. Agent parsed JSON history; root did not independently cold-recompute180 curves.',
        foreign_source_imported=False,foreign_files_modified=False,foreign_processes_interfered=False,
        learning=['Search training included supposedly untouched HOLD; later DEV refit does not erase candidate-selection exposure',
        'Source crossover on complete genomes always takes parent A, surrogate prediction vector is not coefficient vector, per-fold oracle blend differs shared serving weight',
        'Cloud already completed72 two-layer cubic-KAN fits and maskedTransformer negative results; new controlled KAN/VIME variants are not first in those broad classes'],
        limits='Current byte bindings do not prove trial-time source; different folds/recipes cannot be ranked by absolute MAE. Audit is not compliance certification or new gain.'))
    v=snapshot();s=read(ROOT/'CURRENT_STATE.json');s['time']=now()
    for name,review in (('cubic_edge_function','CUBIC_EDGE_FUNCTION_ROOT_ENGINEERING_RESULT_REVIEW.json'),('corruption_origin','CORRUPTION_ORIGIN_ROOT_ENGINEERING_RESULT_REVIEW.json'),('cross_target_exchange','CROSS_TARGET_EXCHANGE_ROOT_ENGINEERING_RESULT_REVIEW.json')):
        d=read(ROOT/'reviews'/review);assert d['complete_internal_pair'] and not d['outer_scored'] and not d['candidate']
        s[name]=dict(status='completed_root_reviewed_internal_pair',root_review='reviews/'+review,review_sha256=sha(ROOT/'reviews'/review),candidate=False,outer_scored=False,formal_reward=False)
    s['adaptive_knot_depth']=dict(status=v['actual_engineering']['adaptive_knot_depth']['status'],actual_training_started=True,source_gate='reviews/ADAPTIVE_KNOT_DEPTH_SOURCE_ROOT_REVIEW.json',source_gate_sha256=sha(ROOT/'reviews/ADAPTIVE_KNOT_DEPTH_SOURCE_ROOT_REVIEW.json'),candidate=False,outer_scored=False)
    s['active_proposal_models']=['model_dream/after_adaptive_knot_depth_feedback']
    s['ready_sources_waiting_complete_root_gate']=['model_dream/after_corruption_diagnostic_feedback','model_dream/after_cross_target_exchange_feedback']
    ar=ROOT/'reviews/ADAPTIVE_KNOT_DEPTH_ROOT_ENGINEERING_RESULT_REVIEW.json'
    assert read(ar)['actual_optimizer_updates']==3200
    s['adaptive_knot_depth'].update(status='completed_root_reviewed_internal_pair_fixed_recipe_stop',root_review=str(ar),review_sha256=sha(ar),actual_optimizer_updates=3200)
    s['next_model_authored_hypotheses']['after_cubic_depth_feedback']='Actual both1600update trajectories completed/root reviewed; fit1.246/.522 versus inner7.069/7.605, best5.718/5.802 still weaker4.990W07; active approximate transport firstdrift.81574min. Both cap exhausted, no stationarity proof, parent0. Complete feedback sent to independent model for a different causal decision, no parameter rescue.'
    s['next_model_authored_hypotheses']['after_corruption_diagnostic_feedback']='Full functional tensor-train matrix transitions versus diagonalCP restriction, ownfit additive origin. SOURCE44prior-science/32repair contracts; repair count100=96IRLS+4ridge with old96evidence preserved and0 independent repair blockers. Await full root source/helper gate, no actual fits.'
    s['next_model_authored_hypotheses']['after_cross_target_exchange_feedback']='Bayesian additive tree posterior topology integration for Iron versus sameburn frozen partition; SOURCE39numerical/38helper contracts. Root complete source/helper gate pending, no actual fits or gain.'
    ticket=ROOT/'releases/diagnostic_E215';verification=read(ticket/'VERIFICATION.json')
    assert sha(ticket/'求放过_bf_tap_predict_round2.zip')==verification['zip_sha256']
    s['diagnostic_submission']=dict(status='EXACT_EXISTING_E215_READY_USER_SUBMISSION_ONLY',path=str(ticket/'求放过_bf_tap_predict_round2.zip'),zip_sha256=verification['zip_sha256'],question='Fixed Iron, whether E217 versus E215 local recipe ranking transfers to official Time',new_training=False,verified_96p52=False,official_feedback_received=False,clock_confounded_37_vs1=True)
    s['foreign_method_learning']='reviews/DEEPSEEK_CLOUD_LEARNING_ROOT_REVIEW.json'
    s['actual_jobs_running_at_update']=sum(x['verified_launcher_alive'] for x in v['actual_engineering'].values())
    s['resources']=dict(time=v['time'],available_gib=v['available_gib'],used_cpu_cores=v['all_machine_used_cores'],logical_cores=v['logical_cores'],memory_reserve_gib=5,threads_per_worker=1,foreign_processes_untouched=True)
    put(ROOT/'CURRENT_STATE.json',s)
    p=read(ROOT/'RESEARCH_PLAN.json');p['latest_update_utc']=now();p['latest_model_selected_source']=['model_dream/after_cubic_depth_feedback']+s['active_proposal_models']
    p['current_internal_frontiers']='Four latest paired pilots fully root reviewed, including real3200adaptive-knot updates. Full feedback sent to next independent Dream model. Function-train repaired SOURCE and Bayesian-tree SOURCE await full root gates, not actual training. Exact old E215 diagnostic ticket ready, not new96.52 or gain. No fixed cutoff; continue model-authored causal depth and distinct origins.'
    p['diagnostic_feedback_scope']='Official aggregate ranking can inform macro transfer diagnosis and hypothesis priority; never numeric fit/calibration/epoch/weights/policy reward or hidden-label inference.';put(ROOT/'RESEARCH_PLAN.json',p)
    t='最新覆盖 '+now()+': KAN/VIME/cross-target三个真实pair已完整root读源/全部selection-refit曲线/冷加载：240optimizerupdates、623pretrain/fineepochs、470jointepochs，均未超匹配W07，不是96.52。KAN末20仍改善，120充分性/收敛未知，独立模型自主选择同learned图深度共同对照+fit-only密度knots/近似transport；新的sourcegate已通过且实际启动，6400updates/4fitscap，actual共同prefix仅1e-10数值MAE对照不冒称逐位。先snapshot/monitor看当前真实状态，source不改/不重启。VIME detector accuracy未超field-majority，cross-target路径活跃仍两目标弱；完整反馈交新独立机制选择。function-train matrixtransitions vs diagonalCP源44synthetic通过但初始ridge solve漏计，作者修100总solves=96IRLS+4ridge及identity；尚未rootactualgate。第三模型仅Bayesian tree proposal，未知收益，不待为在训。DeepSeek/云只读新审计完成，更新已实训KAN/masked覆盖、留出曝光和搜索reward/serving失配证据，非独立重算或合规认证。E215诊断原包已ready，ZIP bfb3c963b2db27db475abe023db40ebefed77485e403c067c906c95394661098，Iron同E217、Time不同；人工一次可检验局部排序迁移，37vs1epoch混杂，不能唯一根因/反推标签。官方best96.5136，无已证96.52。宏观回执诊断不进任何数值fit/校准/epoch/policyreward。20/22全机测量准入native1/5GiB，不称持续满载；其他AI目录进程监督Git不改。'
    t+='\n进一步最新覆盖：adaptiveknot两臂1600updates已各真实完成/root全部3204selection行及16transport解析，最佳5.718/5.802仍弱父，终fit1.246/.522但inner7.069/7.605，深度揭示transfer/过拟合而非未执行。firsttransport drift.81574min，非保函数；fitstationarity未达capexhausted，不证明全局收敛。固定配方STOP，独立模型正在after_adaptive_knot_depth_feedback吸收完整反馈自主新选择。function_train机械修100=96IRLS+4ridge已完成32contracts和0独立阻断；C bayesianpartition源39numerical/38helper已就绪。B/C均尚待root完整source/helper亲读和独立freeze，未实际fit，不将source叫在训或收益。所有actual已自然退出，不重启旧source。'
    with (ROOT/'SUPERVISOR.txt').open('a',encoding='utf8') as f:f.write('\n'+t+'\n')
    (ROOT/'CURRENT_REPORT.txt').write_text('钢铁2 '+now()+'\n\n'+t+'\n\n当前verifiedactual状态：'+str({n:z['status'] for n,z in v['actual_engineering'].items() if n in ('adaptive_knot_depth','function_train')})+'\n','utf8')
    entries={e['path']:e for e in read(ROOT/'PUBLICATION_APPROVED_SOURCE_FILES.json')}
    names=['reviews/monitor_open_frontiers.py','reviews/record_latest_diagnostic_progress.py','reviews/approve_cubic_and_corruption_actual.py','reviews/review_cubic_corruption_actual.py','reviews/review_cross_target_actual.py','reviews/approve_adaptive_knot_actual.py','reviews/DEEPSEEK_CLOUD_LEARNING_ROOT_REVIEW.json']
    for prefix in ('CUBIC_EDGE_FUNCTION','CORRUPTION_ORIGIN','CROSS_TARGET_EXCHANGE'):
        names+=['reviews/'+prefix+n for n in ('_SOURCE_ROOT_REVIEW.json','_INDEPENDENT_SOURCE_REVIEW.json','_ROOT_ENGINEERING_RESULT_REVIEW.json')]
    names+=['reviews/'+n for n in ('CUBIC_EDGE_COMPLETE_COMPACT_CURVES.json','CUBIC_EDGE_POSTFIT_DOMAIN_DIAGNOSTIC.json','CORRUPTION_ORIGIN_COMPLETE_COMPACT_CURVES.json','CROSS_TARGET_EXCHANGE_COMPLETE_COMPACT_CURVES.json','ADAPTIVE_KNOT_DEPTH_SOURCE_ROOT_REVIEW.json','ADAPTIVE_KNOT_DEPTH_INDEPENDENT_SOURCE_REVIEW.json','review_adaptive_knot_actual.py','ADAPTIVE_KNOT_DEPTH_ROOT_ENGINEERING_RESULT_REVIEW.json','ADAPTIVE_KNOT_DEPTH_COMPACT_CURVES.json')]
    names+=['model_dream/after_symbolic_topology_feedback/'+n for n in ('main.py','PROPOSAL.json','SYNTHETIC_REPORT.json','actual_engineering/run.py','actual_engineering/COMPACT.json')]
    names+=['model_dream/after_hinge_broader_search/'+n for n in ('corruption_origin.py','PROPOSAL.json','SYNTHETIC_REPORT.json','actual_engineering/COMPACT/PAIRED.json')]
    names+=['model_dream/target_balance_frontier/'+n for n in ('cross_target_exchange.py','test_synthetic.py','test_execution_guards.py','PROPOSAL.json','SOURCE_MANIFEST.json','actual_engineering/run.py','actual_engineering/COMPACT.json')]
    names+=['model_dream/after_cubic_depth_feedback/'+n for n in ('main.py','synthetic_contracts.py','PROPOSAL.json','SYNTHETIC_REPORT.json','HISTORY_BINDINGS.json','MANIFEST.json','actual_engineering/run.py','actual_engineering/COMPACT.json')]
    names+=['model_dream/deepseek_learning_audit/'+n for n in ('audit.py','EVIDENCE_BINDINGS.json')]
    names+=['releases/diagnostic_E215/'+n for n in ('README.txt','VERIFICATION.json','MANIFEST.json')]
    for n in names:
        if (ROOT/n).is_file():entries[n]=dict(path=n,sha256=sha(ROOT/n))
    put(ROOT/'PUBLICATION_APPROVED_SOURCE_FILES.json',list(entries.values()))
    print(dict(time=s['time'],actual=s['adaptive_knot_depth']['status'],new_candidate=False,foreign_rechecked=len(foreign),foreign_changed=len(changed),approved_files=len(entries)))
if __name__=='__main__':main()
