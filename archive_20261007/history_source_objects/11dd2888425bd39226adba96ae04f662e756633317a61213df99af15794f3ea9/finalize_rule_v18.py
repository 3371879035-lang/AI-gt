"""Record actual sparse-rule feedback and a changed label-role proposal."""
from datetime import datetime,timezone,timedelta
from common import ROOT,read,write,sha,alive
phase=ROOT/'rule_origin_v18';review=read(phase/'FEEDBACK_REVIEW.json')
if alive(read(phase/'DRIVER.json')['identity']):raise RuntimeError('Do not finalize running phase')
if not review['all_checks_passed'] or review['completed_unique_jobs']!=50 or len(read(phase/'reviewed_jobs.json')['reviewed'])!=50:raise ValueError('Complete actual root reviews required')
findings=[
    'All50 source/data/model/prediction/curve/stage hashes and saved inference independently checked; 27 inner plus23 unique blind refits, zero failures.',
    'Six historical forest inner controls and actual T2 outer controls reproduce exactly. Primal/dual gate preceded metric truth.',
    'Leaf fixed/joint generators use exact same actual rule dictionaries and starting functions. Joint refit improves completed FIT by .226729/.244903/.252347 points but reduces completed inner selection by .283446/.290494/.184365.',
    'LP primal/dual gaps are zero to roundoff and actual function RMS changes are .020736/.021515/.021939 normalized Time. This is real coefficient adaptation, not solver failure or inactivity.',
    'Leaf joint selects97/101/111 nonzero coefficients out of139/141/143 rules. Path/internal and multi-field-only alternatives also improve FIT and reduce inner selection in all three folds.',
    'Fixed generator residual leaf corrections already hurt inner selection slightly; merely sparse global refitting magnifies the adverse transfer in this recipe.',
    'All nonlinear residual branches select zero update on all folds. Their outer equality is inherited parent predictions, not a new gain.',
    'Linear Time dev0 inner +.008434 versus actual T2 and +.004674 versus stronger magnitude control fails to transfer: outer -.003807 versus T2 and -.006076 versus stronger control.',
    'Raw22 path-rule direct dual loses4.010291/4.268674/4.433463 points to strong outer parents; this shallow dictionary also fails to represent the original target mapping as well as T2.',
    'Selected winner mean -.002025427571 against actual strongest historical parents. No floor clipping, no candidate promotion or new ZIP.',
    'Static/learned terminal best values match in all three9-arm real replay worlds. No demonstrated exploration policy improvement.',
]
review['causal_findings']=findings;write(phase/'FEEDBACK_REVIEW.json',review)
registry=read(ROOT/'PHASES_REVIEWED.json')
entry=dict(phase=str(phase),unique_RESULT_count=50,failed=0,feedback_review_sha256=sha(phase/'FEEDBACK_REVIEW.json'),reviewed_jobs_sha256=sha(phase/'reviewed_jobs.json'))
registry['phases']=[p for p in registry['phases'] if p['phase']!=str(phase)]+[entry]
total=sum(p['unique_RESULT_count'] for p in registry['phases'])
if total!=749:raise ValueError('Unique-job total changed unexpectedly')
registry.update(total_actual_unique_jobs=total,total_actual_unique_jobs_reviewed=total);write(ROOT/'PHASES_REVIEWED.json',registry)
old=read(ROOT/'RULE_ENSEMBLE_ORIGIN_PROPOSAL.json')
old.update(status='complete_independently_reviewed_not_promoted',completed_counts=dict(inner=27,unique_blind_outer=23,failed=0),
    feedback_review=str(phase/'FEEDBACK_REVIEW.json'),feedback_review_sha256=sha(phase/'FEEDBACK_REVIEW.json'),driver_normal_ended=True,scientific_promotion=False)
write(ROOT/'RULE_ENSEMBLE_ORIGIN_PROPOSAL.json',old)
now=datetime.now(timezone(timedelta(hours=8))).isoformat();proposal_path=ROOT/'DISJOINT_RULE_ESTIMATION_PROPOSAL.json'
proposal=dict(status='causal_proposal_not_implemented',implemented=False,engineering_checked=False,independently_frozen=False,training_started=False,
    created=now,mechanism='Disjoint dictionary-generation and global sparse estimation truth roles with swapped FIT roles',
    actual_source=str(phase/'FEEDBACK_REVIEW.json'),actual_source_sha256=sha(phase/'FEEDBACK_REVIEW.json'),
    actual_curves=str(phase/'REPRESENTATIVE_CURVES_REVIEW.json'),evidence=findings,
    hypothesis_not_proven='Repeated use of the same FIT labels for choosing path geometry and global coefficient adaptation may contribute to the observed adverse transfer. Independent FIT labels for estimation may reduce this adaptation bias; the experiment may still fail and lower effective sample size is a cost.',
    change='Partition FIT into two fixed disjoint roles. Generate a path dictionary only from raw official targets in role A; estimate sparse absolute-risk coefficients only from role E. Swap the roles and average the two predictions. This changes statistical supervision, not lambda/tree count/seed tuning.',
    primary_sources=[dict(title='Predictive learning via rule ensembles',url='https://arxiv.org/abs/0811.1679',inspected_equations=[6,7,10]),
        dict(title='Wager and Athey: honesty/double-sample principle',url='https://arxiv.org/abs/1510.04342',
             inspected='Definition2 and double-sample description',not_claimed='No consistency/asymptotic theorem for our global sparse head or T2 pipeline')],
    finite_branches=['Actual T2/honest forest strong controls','Self-estimated same-A dictionary and same-size A coefficients',
        'Same actual dictionary but disjoint E sparse leaf coefficients','Disjoint E local leaf-response coefficient control',
        'Disjoint E global leaf-plus-internal-path coefficients','Disjoint E multi-field-only coefficients','Raw22 independent disjoint-rule dual'],
    paired_controls_required=['Self vs disjoint must use identical actual generator A dictionary, equal estimation sample budgets and same original-unit objective.',
        'Local leaf response vs global sparse head must use identical actual generator/estimation roles.',
        'Only raw A target labels determine generator; never use T2 residual targets there, because upstream frozen teachers can depend on E labels.',
        'All unit scales are FIT-only; label changes in E must never alter A dictionary thresholds or support selection.'],
    historical_homology=dict(scope='Actual current source inspection plus narrow four local research directories, not all history',
        related_already_exists=['Honest per-tree partition/estimation conditional median forest','Cross-fitted RFM gradient geometry','Row-excluding FIT teachers'],
        proposed_distinction='Global joint sparse absolute-loss refit across a complete fixed rule dictionary with disjoint generator/head label roles, paired against same dictionary self-estimation and local responses.',
        required_next_audit='Inspect all actual related honesty/crossfit sources before implementation; do not rebrand identical per-tree median or repeat already failed RFM.'),
    necessary_engineering_checks=['Actual disjoint role IDs and swapped-role full FIT coverage',
        'Perturb estimation labels: generator dictionary/thresholds unchanged; perturb generator labels may change rules',
        'Independent raw-target generator with no teacher labels or target-unit scaling before its freeze',
        'Same dictionary self/disjoint matched controls, leaf support/backoff features-only',
        'Original-unit LP primal/dual valid and true function/coefficients motion',
        'Query/selection labels never determine dictionary or estimator, fixed ignores selection',
        'Direct NaN parent blind, Time oldIronexact, save-load and exact historical controls'],
    constraints=['Fixed dictionary/penalty budgets, no failed lambda/depth/treecount/seed sweep',
        'T2 used only as legal row-excluded FIT offset and same-FIT query offset',
        'Only label-role separation in dictionary/head is claimed; not full end-to-end theoretical honesty',
        'Own-inner choice frozen before blind outer; original689 sealed; reused dev folds disclosed'],
    external_data_or_weights=False,official_score_used=False,noise_floor_calibrated=False,scientific_promotion=False,new_submission_created=False,
    next_action='Audit actual historical homology, implement changed label-role estimator, test/freeze and finite parallel evaluation. Currently not training.')
write(proposal_path,proposal)
current=read(ROOT/'CURRENT_PHASE.json')
current.update(status='complete_independently_reviewed_not_promoted',updated=now,completed_inner=27,completed_outer=23,failures=0,
    actual_counts_at_handoff=dict(inner=27,unique_blind_outer=23,failed=0),total_actual_unique_jobs_reviewed=total,driver_normal_ended=True,
    completed_review=str(phase/'FEEDBACK_REVIEW.json'),next_origin_real_training_started=False,
    next_independent_origin_proposal=str(proposal_path),next_cause_proposal=str(proposal_path),scientific_promotion=False,new_submission_created=False)
write(ROOT/'CURRENT_PHASE.json',current)
prefix='''最新实测覆盖：rule_origin_v18已正常完成27inner+23unique blind、0fail，driver42208正常结束，禁止重启。root独立复核全部50source/data/model/pred/curve/stage hashes、saved inference、FIT/inner/双目标outer指标、完整曲线/LP证据/实际父子/replay。6旧森林inner和actualT2outer exact，PRE_METRIC_GATE先于truth。749actual unique jobs完成review含controls/refits不是749算法。实际同leaf字典joint refit FIT增加.226729/.244903/.252347，但inner减少.283446/.290494/.184365；LP gap/stationarity正常、函数/系数真正变化，97-111非零，非solver错误。所有非线性Time残差选择0；linear dev0 inner+.008434在outer对T2-.003807/strong-.006076。Raw22 direct对strong低4.01-4.43。winner mean对strong-.002025427571，不推广、不扫lambda/depth/treecount/seed，不出新ZIP。static/learned9arm terminal相同不宣传policy提升。

最新DISJOINT_RULE_ESTIMATION_PROPOSAL.json尚仅提案，源码/检查/freeze/训练未做。下一轮改变标签角色：A raw官方target生成字典，E独立真值估计全局稀疏绝对损失系数，swap两方向平均；必须同A实际字典/self-vs-disjoint同样本数和same-E局部leaf response配对controls，raw22 direct独立dual。不能用依赖E标签的upstream T2残差生成A规则，否则不是真label-role隔离。T2只legalOOF offset；不宣称端到端honesty或Wager定理适用全局head。已实审旧honest森林是逐树邻域median，不是全局规则系数；下一次继续窄同构审核与E标签扰动字典不变、role IDs、support/backoff、LP/query isolation/save-load tests，再freeze有限并行。RFM和crossfit RFM历史已实际存在且负，禁止重开冒新方向。

本次只有下一线提案，无新模型正在训练；正常阶段完成不当daemon故障，不恢复旧drivers。任务仍按22点验收继续，下一次半小时落实有依据的新监督机制，不因无提升结束整体研究。

'''
prior=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf8');at=prior.find('监督本对话 D:\\AI+钢铁')
if at<0:raise ValueError('Persistent contract missing')
prompt=prefix+prior[at:];(ROOT/'SUPERVISOR.txt').write_text(prompt,encoding='utf8')
automation=read(ROOT/'AUTOMATION_UPDATE.json');automation['prompt']=prompt;write(ROOT/'AUTOMATION_UPDATE.json',automation)
print(dict(actual_reviewed_unique_jobs=total,new_rule_phase_complete_not_promoted=True,next_changed_supervision_implemented=False))
