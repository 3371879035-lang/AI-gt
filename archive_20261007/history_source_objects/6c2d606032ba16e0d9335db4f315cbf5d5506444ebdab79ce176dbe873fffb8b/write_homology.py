from pathlib import Path
from datetime import datetime, timezone
import json, hashlib

OUT=Path(__file__).resolve().parent
OWN=Path(r'D:\AI+钢铁\research\bold_search_20261002')
CLOUD=Path(r'C:\Users\huani\Desktop\AI+钢铁云\02_研究工程')
STEEL2=Path(r'D:\AI+钢铁2\research')
def evidence(p, lines, facts):
    p=Path(p)
    return dict(path=str(p), lines=lines, sha256=hashlib.sha256(p.read_bytes()).hexdigest(), facts=facts)

records=[
 evidence(OWN/'structured_residual_v5/loss_model.py','35-73, 96-104, 145-170',
 'Already implemented: FIT-residual correlation ranks all candidate field pairs, selects four; six IMQ knots per field plus36-column tensor pairs; global column mean centering; direct original-unit smooth absolute risk and independent/rate-Time heads; L2 pair penalty. This is not per-pair empirical marginal purification or hard strong-heredity selection.'),
 evidence(OWN/'structured_residual_v5/REPORT.json','all',
 'Completed18+12+12 jobs; selected original-L1 residual line mean delta vs T2=0; honest forest selected line +.00161823. No new submission. Do not treat all V5 as additive-net-only or as never run.'),
 evidence(OWN/'tensor_origin_v7/tensor_model.py','38-118',
 'Already implemented: learned per-field bounded scalar bases, CP/TT high-order products plus additive skip, fixed readout group-norm regularizer. Group penalty is not interaction selection/strong heredity.'),
 evidence(OWN/'tensor_origin_v7/REPORT.json','all',
 'Actual completed21 inner and17 outer jobs; selected mean delta vs previous strong winner=-.05089646166484366, dev2 CP residual outer=-.152689384994531. All-iteration failure is not implied.'),
 evidence(OWN/'orthogonal_origin_v9/orthogonal_model.py','270-291, 308-345',
 'Already implemented: finite3-IRLS profiled original-unit head plus FIT projection U=T-A(A+T), with fixed additive111-column span and cached query projection. This removes finite declared additive overlap, not every univariate function; not exact conditional expectation ANOVA on correlated continuous features.'),
 evidence(OWN/'orthogonal_origin_v9/METHOD.md','FIT-only projection section',
 'Explicitly states orthogonality only to retained frozen FIT basis; inaccurate to call guaranteed pure high-order interactions.'),
 evidence(OWN/'orthogonal_origin_v9/REPORT.json','all',
 'Actual24inner/20outer jobs completed; selected terminal mean delta vs previous actual strong winner=0. No new strong-parent gain.'),
 evidence(STEEL2/'20261002_until22/tensor_anova.py','17-22, 51-67',
 'Already implemented: distinct-field elementary symmetric interactions order2/3, learned field effects, reference-anchor subtraction. Anchor removal is not conditional/marginal purification.'),
 evidence(STEEL2/'20261002_until22/BATCH_12_PROPOSAL.json','19',
 'Explicitly disclaims orthogonal functional ANOVA under correlated features.'),
 evidence(CLOUD/'cloud_steel_high_upside_20261001/sparse_projection_pursuit/model.py','24, 97',
 'Actual group-LASSO already present: teacher block penalty .0003,5000 FISTA steps, block proximal shrinkage. Generic group penalty is not new.'),
 evidence(CLOUD/'cloud_steel_high_upside_20261001/sparse_projection_pursuit/REPORT.md','results and selected-step sections',
 'Axis/sparse/dense learned projections and squared/LAD profiled heads actually ran. Direction learning or original-unit risk alone are not new.'),
 evidence(CLOUD/'cloud_steel_high_upside_20261001/pressure_group_hierarchy_20261002/REPORT.md','Exact model and Result sections',
 'Actual13 main/pair block smoothing hierarchy, empirical-Bayes scales, unchanged1255-column source geometry; source warns pair blocks overlap additive spans. Repeat outer group-global=-.00021529; not proof all hierarchical selection fails.'),
 evidence(CLOUD/'cloud_steel_high_upside_20261001/joint_tensor_v3/REPORT.md','What actually changed section',
 'Actual rank4 quadratic/rank2 cubic across43 primitives, differentiable FIT projection against full main/pair design, unit-norm directions, full dual output. All learned checkpoints selected0; not proof high-order classes exhausted.'),
 evidence(OWN/'next_mechanisms_v2/PROPOSAL.md','5',
 'GrowNet stagewise weak-function growth and global corrective optimization already implemented from actual FIT GP.'),
 evidence(OWN/'oblique_origin_v10/PROPOSAL.md','main mechanism paragraph',
 'Actual learned-projection natural spline stagewise birth-only versus corrective revisiting older functions already covered. Generic forward-stagewise proposal is not new.'),
 evidence(CLOUD/'cloud_steel_hypotheses/run_ebm_cv.py','7,14,17-28,31-42',
 'Actual interpret.glassbox ExplainableBoostingRegressor, main-only/5/10interactions, none/log targets,4/8bags,5000maxround. EBM/GA2M naming alone is not new.'),
 evidence(CLOUD/'cloud_steel_hypotheses/results_ebm_first.jsonl','all6records',
 'Six completed records, all no error; best initial ebm_log_i10_b128 score95.9786566089506 on historical5fold protocol.'),
 evidence(CLOUD/'cloud_steel_hypotheses/results_ebm_refine.jsonl','all8records',
 'Eight completed records, all no error; best ebm_log_i10_b64_l2 score96.0101157892508. Cannot compare this historical protocol score directly to current96.3 scopes or official score.'),
 evidence(CLOUD/'cloud_steel_high_upside_20261001/tabm_mini/REPORT.md','8-19',
 'TabM-mini16input adapters and separate heads/shared2x128body with mean individual-member MAE already trained; same-init loss-placement control. proper95.8639067142 vs MAE-of-mean95.7861982719; rejected deployment.'),
 evidence(OWN/'oblivious_origin_v15/REPORT.json','all',
 'Actual NODE-inspired learned oblivious routing phase completed; not a new architecture candidate.'),
 evidence(STEEL2/'20261003_until11/reviews/OBLIVIOUS_TREE_HISTORY_ROOT_REVIEW.json','all',
 'Six actual E239/E240 sparsemax/sigmoid oblivious-tree jobs reviewed and followup stopped; improved over frozen routing but remained below same-scope W07. NODE name is not a new direction.')
]
report={
 'schema':'new_method_history_homology_v1',
 'checked_utc':datetime.now(timezone.utc).isoformat(),
 'scope':'Read-only bounded four-project source/report search. No original code execution, model fitting, process inspection, or edits. Key-word hits were followed to the listed exact source or actual result files; packaged dependencies and repeated artifact/snapshot copies excluded from broad content scans.',
 'search_roots':[str(OWN),r'D:\AI+钢铁1\driver',str(STEEL2/'20261002_until22'),str(CLOUD/'cloud_steel_high_upside_20261001'),str(CLOUD/'cloud_steel_hypotheses')],
 'queries':['GA2M/GAMI-Net/ExplainableBoosting','functional ANOVA/purification/clarity','strong heredity/hierarchical sparsity/group lasso/proximal groups','stagewise/backfitting/cyclic boosting','TabM/BatchEnsemble/MiniEnsemble','NODE/ODST/entmax/sparsemax/oblivious'],
 'evidence':records,
 'already_done':[
   'Raw/additive low-order functions plus tensor pairs, target-specific field supports and original-unit risk.',
   'Learned CP/TT factor bases and fixed head group norm.',
   'Finite frozen-additive-span orthogonal projection with differentiable profiled robust head.',
   'Reference-anchor interaction subtraction and distinct-field factorization.',
   'Generic group-LASSO proximal updates and block smoothing hyperparameters.',
   'Stagewise weak-function growth, corrective old-function revisiting and additive-tree backfitting.',
   'Official-package EBM main/interaction fits, TabM-mini individual-member-loss joint training and NODE-inspired oblivious routing.'
 ],
 'candidate_specific_gap':{
   'status':'NOT_FOUND_IN_LISTED_BOUNDED_SEARCH; not all-history proof',
   'mechanism':'A declared training pipeline that first fits explicit main functions, then learns selected pairwise residual functions with empirical marginal/clarity constraints, applies genuinely hierarchical interaction selection, then jointly refines under original-unit target risk while preserving a stated identifiable decomposition.',
   'why_more_specific_than_prior':'The inspected V5 only centers feature columns and ranks four pairs once; V9 projects only against a frozen finite additive span; anchored tensor ANOVA removes one reference value; PPR group-LASSO has no checked interaction-to-main strong-heredity constraint. EBM already has main/interaction stages, so staging by itself cannot carry novelty.',
   'critical_math_requirements':[
     'State the measure/finite bin or basis space used for purification. Correlated-feature conditional orthogonality is not obtained merely by subtracting global means or a reference point.',
     'Transfer removed interaction main/constant contributions to the corresponding main/intercept so total predictions remain unchanged at purification; verify empirical marginal residual constraints.',
     'An overlapping group penalty may encourage heredity without guaranteeing nonzero main functions for every selected pair. Do not claim hard strong heredity unless the exact selection rule/constraint enforces its stated definition.',
     'Separate causal contrasts: same basis and raw-loss, with/without empirical purity, then hierarchy/staging if separately admitted; not a simultaneous architecture/objective/budget change with one winner.',
     'Require source implementation and real feedback-driven next-stage decisions; do not treat the absence of a name as evidence of absence of the algorithm.'
   ],
   'what_is_not_new':['GAMI-Net name','one more pair spline','generic L1/group LASSO','main then interaction stages alone','renaming V9 finite projection as complete function ANOVA'],
   'current_implementation_status':'No new implementation or training performed by this audit.'
 },
 'additional_requested_scout':{
   'TabM_mini':'Rejected as novel; explicit actual history supplied immediately to cloud proposer. Full BatchEnsemble all-layer fast weights were not exhaustively ruled out, but mini-to-full variation is not by itself a justified structural reset.',
   'NODE_ODST':'Rejected as novel; ownV15 and steel2E239/E240 actual histories supplied immediately to cloud proposer.'
 },
 'limits':['Finite old budgets are not proof the architecture families are exhausted.','Selected inner and reused outer evidence is not untouched confirmation.','Exact historical source/report hashes are provenance, not fresh rerun.','No score promise, no ZIP, no row data disclosed.']
}
report['actor_selected_specific_adaptation_review']={
 'status':'NO_COMPLETED_EXACT_HOMOLOG_FOUND_IN_LISTED_SEARCH; bounded and not a global novelty claim',
 'proposal':'Cold21numeric univariate neural functions plus nominal spout;500-update initial main segment. Freeze these learned main functions; four historical pairs (fuel_rate,all_quality), (coal_rate,all_quality), (lower_press_diff,coke_rate), (upper_press_diff,coke_rate) learn bivariate residual functions. Same-initialization P original-unit MAE versus C MAE+0.1*sum(abs(mean_FIT(f_main*h_pair))). Targets independent.',
 'old_parts':['The four pair supports are inherited, not newly discovered.','Main+pair decomposition and main-before-interaction staging already exist in different previous models.','Original-unit risk and finite staged learning already exist.'],
 'specific_difference':'The inspected historical sources do not implement this frozen cold-neural-main-to-bivariate-neural-residual training graph with a matched explicit empirical inner-product clarity penalty. V5 used fixed IMQ bases and L2; V9 subtracts finite additive-span projections; EBM uses boosted tree terms; tensorANOVA uses reference anchoring and factor products.',
 'claims_to_avoid':['Hard or strong heredity','FAST interaction discovery','Exact empirical conditional centering','Orthogonality to all possible main functions','Full GAMI-Net paper reproduction','500 updates prove main-function convergence'],
 'essential_future_checks':['Write the precise centered/uncentered main and pair conventions. Monitor means and empirical inner products so constant drift does not masquerade as interaction clarity.','Clarity against the current fixed f_j and f_k is weaker than E[h|x_j]=E[h|x_k]=0. If either main effect is near zero, corresponding penalty supplies little constraint.','Freeze-main parameters and normalization must remain exact during P/C interaction training; both arms restore identical completed main state and interaction init.','Penalty must backpropagate into interaction networks; current fixed main output is a constant coefficient for this stage.','A matched nonzero-clarity fixture and same-batch P/C gradient comparison must show the chosen penalty is active.','Select only allowed completed checkpoints using own-inner; finite first segment is a feedback opportunity, not automatic refusal or continuation to a cap.']
}
OUT.mkdir(parents=True,exist_ok=True)
(OUT/'HOMOLOGY.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
summary='''历史同构反证摘要

已经做过：V5低阶主函数+4个FIT相关筛选pair，V7自适应CP/TT+group norm，V9冻结加性span净化+IRLS，钢铁2anchored distinct-field ANOVA；云端group-LASSO、压力group smoothing、PPR、CP；own GrowNet/V10 stagewise与corrective；官方EBM共14recipe、TabM-mini、NODE均有实际训练记录。

不能把加性+交互、普通group penalty、阶段训练、正交投影或GAMI/EBM名字单独说成新机制。

限定范围尚未找到的具体完整链：主函数先拟合→pair残差学习→声明FIT经验分布上的边际clarity/净化→具有明确含义的层次交互选择→原单位风险joint refine。最关键差异必须在净化与层次选择的数学/实现，不是追加pair。V9仅对有限冻结加性空间正交；anchor/全局中心化不是相关输入下完整函数ANOVA。EBM已有main-interaction分阶段，因此单纯“阶段化”不足。

这是有边界的未找到，不是全历史首次。未新训练、未改原文件。详见HOMOLOGY.json的21个直接源码/实际报告哈希证据。
'''
(OUT/'SUMMARY.txt').write_text(summary,encoding='utf-8')
print(json.dumps({'path':str(OUT/'HOMOLOGY.json'),'evidence_count':len(records),'sha256':hashlib.sha256((OUT/'HOMOLOGY.json').read_bytes()).hexdigest()},ensure_ascii=False))
