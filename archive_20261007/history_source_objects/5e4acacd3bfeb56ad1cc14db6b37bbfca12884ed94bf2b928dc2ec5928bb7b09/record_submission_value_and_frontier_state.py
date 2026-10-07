"""Preserve the E215 recommendation correction and current actual execution states."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'reviews'))
from runner import read,put,sha,now
from monitor_open_frontiers import snapshot
def main():
    ticket=ROOT/'releases/diagnostic_E215';old=ticket/'README_RECOMMENDATION_V1.txt'
    if not old.exists():old.write_bytes((ticket/'README.txt').read_bytes())
    policy=ROOT/'reviews/SUBMISSION_INFORMATION_VALUE_POLICY.json'
    put(policy,dict(time=now(),user_stated_submission_allowance=5,remaining_count_not_inferred=True,
        requirement='Diagnostic feedback must clearly inform subsequent research decisions, not merely yield another score',
        E215_priority_recommendation_withdrawn=True,E215_reason='Only tests one recipe-ranking transfer; objective and37vs1epochs confounded; little ability to choose a causal repair under scarce submissions',
        E215_archive_retained=True,E215_zip_sha256=sha(ticket/'求放过_bf_tap_predict_round2.zip'),
        submission_is_manual_only=True,currently_qualified_diagnostic_submission=None,
        criteria=['State two competing explanations and what a single aggregate receipt can actually distinguish',
        'Use existing receipts and exact prediction/file identity before spending another slot',
        'Bind official data version and isolate a meaningful model/serving change; disclose remaining confounds',
        'Predeclare different concrete training decisions for better/worse/indistinguishable feedback',
        'Explain why the decision cannot be made from current internal and archived evidence',
        'Compare expected diagnostic value against a best new candidate submission; do not recommend low-value old files'],
        uncertainty='No single receipt can guarantee unique root-cause identification; inconclusive outcomes must be declared beforehand',
        feedback_boundary='Archive and macro diagnosis only; no numerical score fitting, calibration, epoch/weight reward, rowwise inverse labels or official-answer approximation'))
    (ticket/'README.txt').write_text('E215档案包：已撤回优先诊断提交建议\n\n用户明确只有5次机会，反馈必须明显帮助后续研究。E215只能检查这一对recipe的局部排序是否迁移，且目标与37vs1训练轮数同时改变，无法区分原因；当前信息价值不足，不建议为此占用一次机会。\n\n原ZIP保持逐字节不变，仅作档案。若已提交，分析已有回执，不再重复交。原推荐说明完整保存在README_RECOMMENDATION_V1.txt；其“唯一推荐”已由本次更正覆盖。\nZIP SHA256：'+sha(ticket/'求放过_bf_tap_predict_round2.zip')+'\n\n新标准见reviews/SUBMISSION_INFORMATION_VALUE_POLICY.json。当前没有符合标准的新诊断提交建议，不承诺96.52或唯一根因。\n','utf8')
    mf=read(ticket/'MANIFEST.json');mf.update(status='EXACT_ARCHIVE_PRIORITY_RECOMMENDATION_WITHDRAWN',recommendation_correction='reviews/SUBMISSION_INFORMATION_VALUE_POLICY.json')
    mf['files']['README.txt']=sha(ticket/'README.txt');mf['files'][old.name]=sha(old);put(ticket/'MANIFEST.json',mf)
    v=snapshot();s=read(ROOT/'CURRENT_STATE.json');s['time']=now()
    s['diagnostic_submission'].update(status='E215_PRIORITY_RECOMMENDATION_WITHDRAWN_INFORMATION_VALUE_INSUFFICIENT',priority_recommended=False,policy='reviews/SUBMISSION_INFORMATION_VALUE_POLICY.json',user_stated_submission_allowance=5)
    for name,gate in (('function_train','FUNCTION_TRAIN_SOURCE_ROOT_REVIEW.json'),('bayesian_partition','BAYESIAN_PARTITION_SOURCE_ROOT_REVIEW.json')):
        x=v['actual_engineering'][name];s[name]=dict(status=x['status'],source_gate='reviews/'+gate,source_gate_sha256=sha(ROOT/'reviews'/gate),actual_training_started=True,candidate=False,outer_scored=False)
    s['function_train'].update(status='INCOMPLETE_RESOURCE_COLD_FAILURE_NOT_SCIENTIFIC_NEGATIVE',actual_fits_completed=2,optimizer_epochs=324,optimizer_steps=3160,origin_solves=50,transitions_started=False,
        root_diagnosis='reviews/FUNCTION_TRAIN_ACTUAL_FAILURE_DIAGNOSIS.json',selected_cold_recovery_gate='reviews/FUNCTION_TRAIN_COLD_RECOVERY_ROOT_GATE.json',selected_cold_recovery_status=read(ROOT/'runtime/function_train_cold_recovery_ACTUAL_PROCESS.json')['status'],refit_terminal_models_unavailable=True)
    s['bayesian_partition'].update(status='completed_root_reviewed_internal_pair_no_candidate',actual_fits=4,actual_backfit_sweeps=545,root_review='reviews/BAYESIAN_PARTITION_ROOT_ENGINEERING_RESULT_REVIEW.json')
    s['ready_sources_waiting_complete_root_gate']=[]
    s['active_proposal_models']=[]
    s['numerical_gate_deferred_sources']=['model_dream/after_adaptive_knot_depth_feedback','model_dream/after_partition_posterior_feedback']
    s['next_model_authored_hypotheses']['after_corruption_diagnostic_feedback']='Actual diagonal2fits324epochs3160steps completed; independent cold preimport memory failure, transitions never started. Not scientific negative. Saved selected evidence only can undergo separately gated zero-fit recovery; refit/terminal missing; do not re-fit silently.'
    s['next_model_authored_hypotheses']['after_cross_target_exchange_feedback']='Four actual545sweeps rootreviewed: topology-active27.207t vsfrozen29.890t, sameinnerW0720.112t. Same-clock benefit and terminal160 continuing descent, no convergence/gain. Independent model selected a reversible cherry migration inference-graph depth version; SOURCE only, numerical gate deferred.'
    s['resources']=dict(time=v['time'],available_gib=v['available_gib'],used_cpu_cores=v['all_machine_used_cores'],logical_cores=v['logical_cores'],memory_reserve_gib=5,threads_per_worker=1,foreign_processes_untouched=True)
    s['actual_jobs_running_at_update']=sum(x['verified_launcher_alive'] for x in v['actual_engineering'].values());put(ROOT/'CURRENT_STATE.json',s)
    plan=read(ROOT/'RESEARCH_PLAN.json');plan['latest_update_utc']=now()
    plan['current_internal_frontiers']='B completed only diagonal selection/refit then resource cold failure; no scientific rejection and no transitions yet. C fourfits545sweeps complete/root reviewed, mechanism improves weak control but notW07. Model-authored GroupSort and reversible cherry inference depth SOURCES pending numerical resource gates, no actual fits. E215 priority recommendation withdrawn; five scarce submissions require decision-changing diagnostic value.'
    plan['submission_information_policy']='reviews/SUBMISSION_INFORMATION_VALUE_POLICY.json';put(ROOT/'RESEARCH_PLAN.json',plan)
    text='最新覆盖 '+now()+': 用户只有5次提交，诊断反馈须明显改变后续研究；撤回E215优先推荐，原ZIP不改、原推荐存档，不能把37vs1混杂排序票当根因票。新标准SUBMISSION_INFORMATION_VALUE_POLICY，无合格新票，不自动提交。B function_train已真实完成diagonal2fit324epoch3160step50origin solves，冷加载子进程preimport5.9内存失败、transitions未启动；原故障和源保留，不判科学负结果。仅selected模型保存，独立0-fit recovery已新gate但资源DEFERRED；refit/terminal无模型不能编造恢复。C BayesianPartition4fit545sweeps已root读源/解析全部curves/冷证据：moving27.207t优于frozen29.890t但W0720.112t；同钟有机制收益、160末段仍降，非收敛/候选。独立模型自选同族可逆cherry split迁移推断图深挖，SOURCE2cc1982f12678358b2aff3a0f3c5c55c9b2ebf7bff0d2e755b98b808a48fa5fd，helper6722931b38c4ed00fafe3dce1e72bf17def3332d42c95a0b3376a29e66d9b5bd，数值门槛DEFERRED未执行。GroupSort SOURCE同样0/10合成，通过数仅0；独立source0静态阻断不代表数值通过，排序为全局非扩张并非全局距离保持。源写作不叫在训。正式仍32completed/0failed，无新官方gain/候选ZIP，20/22测量准入native1/5GiB，不触其他AI。下一检查先snapshot/monitor精确PID和START；资源足够才一次合成/0-fit冷恢复，原snapshot不改、不重复训练。'
    with (ROOT/'SUPERVISOR.txt').open('a',encoding='utf8') as f:f.write('\n'+text+'\n')
    (ROOT/'CURRENT_REPORT.txt').write_text(text+'\n','utf8')
    entries={e['path']:e for e in read(ROOT/'PUBLICATION_APPROVED_SOURCE_FILES.json')}
    names=['reviews/record_submission_value_and_frontier_state.py','reviews/SUBMISSION_INFORMATION_VALUE_POLICY.json','reviews/monitor_open_frontiers.py','reviews/approve_function_train_actual.py','reviews/FUNCTION_TRAIN_SOURCE_ROOT_REVIEW.json','reviews/FUNCTION_TRAIN_COUNT_REPAIR_INDEPENDENT_SOURCE_REVIEW.json','reviews/FUNCTION_TRAIN_ACTUAL_FAILURE_DIAGNOSIS.json','reviews/approve_function_train_cold_recovery.py','reviews/FUNCTION_TRAIN_COLD_RECOVERY_ROOT_GATE.json','reviews/approve_bayesian_partition_actual.py','reviews/review_bayesian_partition_actual.py','reviews/BAYESIAN_PARTITION_SOURCE_ROOT_REVIEW.json','reviews/BAYESIAN_PARTITION_INDEPENDENT_SOURCE_REVIEW.json','reviews/BAYESIAN_PARTITION_ROOT_ENGINEERING_RESULT_REVIEW.json','reviews/BAYESIAN_PARTITION_COMPACT_CURVES.json','reviews/GROUPSORT_INDEPENDENT_SOURCE_REVIEW.json','reviews/groupsort_synthetic_independent_once_20261003/EXECUTION_REPORT.json']
    names+=['model_dream/after_corruption_diagnostic_feedback/'+n for n in ('main.py','synthetic_contracts.py','SYNTHETIC_REPORT.json','MODEL_DECISION.md','PROTOCOL.json','PROPOSAL.json','actual_engineering/run.py','engineering_count_fix/count_contracts.py','engineering_count_fix/COUNT_CONTRACT_REPORT.json','cold_evidence_recovery/run.py','cold_evidence_recovery/PROTOCOL.json','cold_evidence_recovery/AST_ONLY_REPORT.json')]
    names+=['model_dream/after_cross_target_exchange_feedback/'+n for n in ('bayesian_partition.py','actual_engineering/run.py','test_synthetic.py','test_execution_contracts.py','MODEL_DECISION.json','PROTOCOL.json','PROPOSAL.json','SYNTHETIC_CONTRACT_RESULTS.json','EXECUTION_CONTRACT_RESULTS.json')]
    names+=['releases/diagnostic_E215/'+n for n in ('README.txt','README_RECOMMENDATION_V1.txt','MANIFEST.json')]
    for n in names:
        if (ROOT/n).suffix not in ('.py','.txt','.json'):
            entries.pop(n,None)
        elif (ROOT/n).is_file():entries[n]=dict(path=n,sha256=sha(ROOT/n))
    put(ROOT/'PUBLICATION_APPROVED_SOURCE_FILES.json',list(entries.values()))
    print(dict(time=s['time'],E215_recommended=False,actual_jobs_running=s['actual_jobs_running_at_update'],C_reviewed=True,B_complete=False,new_candidate=False))
if __name__=='__main__':main()
