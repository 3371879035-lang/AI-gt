"""Actual negative feedback and a structurally distinct sparse-rule proposal."""
from datetime import datetime,timezone,timedelta
from common import ROOT,read,write,sha,alive
phase=ROOT/'natural_origin_v17';review=read(phase/'FEEDBACK_REVIEW.json')
if alive(read(phase/'DRIVER.json')['identity']):raise RuntimeError('Do not close a running phase')
if not review['all_checks_passed'] or review['completed_unique_jobs']!=44 or len(read(phase/'reviewed_jobs.json')['reviewed'])!=44:raise ValueError('Complete root reviews required')
findings=[
    'All44 hashes/saved inference/selected FIT likelihood/original-unit scores independently verified; full stage trajectories source-bound and reviewed.',
    'All Gaussian/Laplace Time residuals choose stage0 on every fold. They reproduce parent predictions, not new gains.',
    'Gaussian natural Time at stage64 improves selection over matched ordinary Time by 0.96545/0.91763/0.74666, but all still fall below their initial T2 selection.',
    'Ordinary Time FIT scores rise to97.29166/97.32693/97.29376 while selection falls to95.11134/95.28347/95.52366. Natural Time limits FIT improvement and hurts selection less, not enough to beat strong parents.',
    'Actual location and scale updates are nonzero; all64 FIT stages accepted in these recipes. It is not an implementation stall or lack of parameter motion.',
    'Natural Gaussian direct loses2.08593/2.08114/2.20834 to strongest local parents; natural Laplace direct loses2.20109/2.26079/2.58353. NLL objective and this finite representation do not reproduce the strong parent.',
    'No prediction floor clipping observed. Safety bounds and distribution scales are not noise-floor estimates.',
    'Selected winner mean delta against actual strongest historical parent is0, consisting of inherited controls/zero-update parent. Against T2 alone the small inherited forest gain is not a V17 gain.',
    'Static/learned replay terminal values equal in all three actual worlds; no demonstrated exploration-policy improvement.',
]
review['causal_findings']=findings;write(phase/'FEEDBACK_REVIEW.json',review)
registry=read(ROOT/'PHASES_REVIEWED.json')
entry=dict(phase=str(phase),unique_RESULT_count=44,failed=0,feedback_review_sha256=sha(phase/'FEEDBACK_REVIEW.json'),reviewed_jobs_sha256=sha(phase/'reviewed_jobs.json'))
registry['phases']=[p for p in registry['phases'] if p['phase']!=str(phase)]+[entry]
total=sum(p['unique_RESULT_count'] for p in registry['phases'])
if total!=699:raise ValueError('Unique-job total changed unexpectedly')
registry.update(total_actual_unique_jobs=total,total_actual_unique_jobs_reviewed=total);write(ROOT/'PHASES_REVIEWED.json',registry)
old=read(ROOT/'NATURAL_DISTRIBUTION_ORIGIN_PROPOSAL.json')
old.update(status='complete_independently_reviewed_not_promoted',completed_counts=dict(inner=24,unique_blind_outer=20,failed=0),
    feedback_review=str(phase/'FEEDBACK_REVIEW.json'),feedback_review_sha256=sha(phase/'FEEDBACK_REVIEW.json'),driver_normal_ended=True,scientific_promotion=False)
write(ROOT/'NATURAL_DISTRIBUTION_ORIGIN_PROPOSAL.json',old)
now=datetime.now(timezone(timedelta(hours=8))).isoformat()
proposal_path=ROOT/'RULE_ENSEMBLE_ORIGIN_PROPOSAL.json'
proposal=dict(status='causal_proposal_not_implemented',implemented=False,engineering_checked=False,independently_frozen=False,training_started=False,
    created=now,mechanism='FIT-only conjunction-rule dictionary plus joint sparse original-unit absolute-loss refit',
    actual_source=str(phase/'FEEDBACK_REVIEW.json'),actual_source_sha256=sha(phase/'FEEDBACK_REVIEW.json'),actual_curve_review=str(phase/'REPRESENTATIVE_CURVES_REVIEW.json'),
    evidence=findings,change='Stop likelihood-location/scale boosting. Extract a fixed finite dictionary of FIT-derived decision-path conjunctions, then jointly re-estimate rule coefficients for original-unit absolute error and sparsity instead of sequentially retaining density-coordinate tree updates.',
    primary_sources=[dict(title='Predictive learning via rule ensembles',url='https://arxiv.org/abs/0811.1679',inspected_sections=['2','3'],inspected_equations=[4,6],full_equation_audit_before_implementation_required=True),dict(url='https://doi.org/10.1214/07-AOAS148')],
    hypothesis_not_proven='A joint sparse coefficient solve over explicit multi-field conjunctions may avoid retaining unstable sequential corrections; not guaranteed to improve the already strong T2/forest.',
    finite_branches=['Actual T2/honest forest controls','Raw linear original-unit absolute-loss residual control','Leaf-rule joint sparse Time residual','Leaf plus internal-path conjunction sparse Time residual','Multi-field conjunction-only sparse Time residual','Raw22 independent rule-based dual output'],
    paired_control_required='Same generated rule dictionary fixed generator coefficients versus jointly re-estimated sparse coefficients. Separate dictionary changes from head/optimization changes.',
    structural_constraints=['Every rule is a canonical conjunction of FIT-derived intervals; do not use arbitrary test-defined bins or IDs.',
        'FIT-only tree generation/support/normalization; no query feature or label choices.',
        'Joint normalized original-unit absolute loss plus fixed predeclared L1 penalty; report primal/dual solver validity, no parameter grid.',
        'Raw linear and actual strong T2/forest controls required; a weak-control win is not promotion.',
        'Track true multi-field rule count/support, active coefficients and actual fitted function change.',
        'No post-hoc query mixing; own-inner select completed frozen structure before outer.'],
    historical_homology=dict(scope='Narrow four actual D:/AI+钢铁 research source directories; not all history',rulefit_keyword_matches_found=False,global_novelty_claim=False,
        existing_related_mechanisms=['Adaptive MARS hinge-product dictionary and global coefficient refit','Ordinary CatBoost/forest partitions','Oblivious learned routing','Honest forest conditional median'],
        required_next_audit='Inspect actual hinge/forest sources before implementation; if truly same mechanism, select a different mechanism instead of rebranding.',
        proposed_distinction='Multivariate interval-conjunction rules from complete decision paths and global sparse original-unit absolute-loss solve, rather than hinge products or sequential distribution gradients.'),
    necessary_engineering_checks=['Exact path-rule equivalence to tree leaves and complete partition mass','Canonical interval/conjunction logic, repeated-field intersection and boundary handling',
        'FIT-only support/dictionary and query perturbation isolation','Declared absolute-loss/L1 objective and primal-dual solver validation',
        'Fixed dictionary control exact and actual coefficient/function movement','Direct NaN parent blindness and residual oldIronexact/save-load','Actual historical same-fold controls and independent freeze'],
    no_failed_tree_depth_seed_stage_grid=True,external_weights_or_data=False,official_score_used=False,
    noise_floor_calibrated=False,scientific_promotion=False,new_submission_created=False,
    original689_not_exploration_reward=True,next_action='Historical homology/equation audit, implement finite paired rule mechanism, tests, independent freeze and resource-aware parallel execution; currently not training.')
write(proposal_path,proposal)
current=read(ROOT/'CURRENT_PHASE.json')
current.update(status='complete_independently_reviewed_not_promoted',updated=now,completed_inner=24,completed_outer=20,failures=0,
    actual_counts_at_handoff=dict(inner=24,unique_blind_outer=20,failed=0),total_actual_unique_jobs_reviewed=total,driver_normal_ended=True,
    completed_review=str(phase/'FEEDBACK_REVIEW.json'),next_origin_real_training_started=False,
    next_independent_origin_proposal=str(proposal_path),next_cause_proposal=str(proposal_path),scientific_promotion=False,new_submission_created=False)
write(ROOT/'CURRENT_PHASE.json',current)
prefix='''最新实测覆盖：natural_origin_v17已正常完成24inner+20unique blind、0fail，driver32672正常结束，不重启。root复核全部44source/data/model/pred/curve/stage hashes、saved inference/selected NLL、原单位双目标metric及全实际STAGES/曲线/父子/replay；6旧森林inner及actualT2outer exact，PRE_METRIC_GATE先过全部blind哈希才metrictruth。当前699actual unique jobs完成review含controls/refits不是699算法。所有Gaussian/Laplace Time residual三折选stage0；64stage natural比ordinary selection高.96545/.91763/.74666，但仍未胜初始父。ordinary FIT约97.3而selection95.1-95.5，自然梯度少过拟合但不足增益。所有64FIT step实际接受、mu/scale均更新、pointfloor0，不是停止/实现失效。独立Gaussian/Laplace direct对strong低约2.08-2.58。winner对strong0来自继承/zero父，不推广、不出新ZIP、不扫depth/seed/stage。static/learned terminal均同不宣传policy提升。

V16也正常结束44且root已review，conditionalShape学到但不胜强父，NLL好未转WMAPE；勿重开bins/width/epochs/seed或历史已有ordinary auxiliary pinball。

最新RULE_ENSEMBLE_ORIGIN_PROPOSAL.json仍只是提案，源码/检查/freeze/训练未做。改变为FIT-only路径区间conjunction字典＋全局稀疏原单位绝对误差系数重估，配对同字典fixed generator coefficients/joint refit、rawlinear、leaf/internal path、多字段interaction-only及raw22 independent dual。Primary RuleFit eq4/6已读；下一次先审实际MARS/森林历史同构，若同构换不同机制，不重名。完整规则语义/leaf等价、FIT support/isolation、LP objective和primal-dual、真实coefficient/function movement/保存加载checks后独立freeze有限排队。当前没有下一线NN/模型在训，不能把提案或继承强父当候选。不恢复已完成drivers。下一次半小时检查落实合理新结构，不因无提升结束研究。

'''
prior=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf8');at=prior.find('监督本对话 D:\\AI+钢铁')
if at<0:raise ValueError('Persistent contract missing')
prompt=prefix+prior[at:];(ROOT/'SUPERVISOR.txt').write_text(prompt,encoding='utf8')
automation=read(ROOT/'AUTOMATION_UPDATE.json');automation['prompt']=prompt;write(ROOT/'AUTOMATION_UPDATE.json',automation)
print(dict(actual_reviewed_unique_jobs=total,natural_phase_complete_not_promoted=True,next_rule_mechanism_implemented=False))
