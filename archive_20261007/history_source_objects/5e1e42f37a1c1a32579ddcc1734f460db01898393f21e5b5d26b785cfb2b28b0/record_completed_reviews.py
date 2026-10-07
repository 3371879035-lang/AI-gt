"""Codex's causal findings on the now-complete first two depth levels."""
from pathlib import Path
from datetime import datetime,timezone
from controller import read,save
ROOT=Path(__file__).resolve().parent

def record(rid, family, experiments, decision, explanation, result_exp):
    ledger=read(ROOT/'REVIEW_LEDGER.json',[])
    if any(x['review_id']==rid for x in ledger):return
    keys=[e+'_'+f for e in experiments for f in ('dev0','dev1')]
    if not all((ROOT/'results'/(k+'.json')).exists() for k in keys):return
    results=[read(ROOT/'results'/(k+'.json')) for k in keys]
    chosen=[r for r in results if r['experiment_id']==result_exp]
    jobs=[read(ROOT/'jobs'/(k+'.json')) for k in keys]
    event=dict(review_id=rid,created_at=datetime.now(timezone.utc).isoformat(),family=family,
        job_ids=keys,valid_evidence=True,evidence_scope='two reused development folds, one family-depth decision event',
        recipe_hash=next(j['recipe_hash'] for j in jobs if j['experiment_id']==result_exp),
        source_hash=chosen[0]['source_hash'],decision=decision,
        delta_vs_matched_parent=sum(x['score_delta_vs_same_local_parent'] for x in chosen)/len(chosen),
        seconds=sum(x['seconds'] for x in results),causal_diagnosis=explanation,
        metrics=[dict(job_id=x['job_id'],local=x['metrics'],train=x['train_metrics'],inner=x['selection_metrics'],
            selected_settings=x['selected_settings']) for x in results],
        official_scores_used_in_numeric_reward=False,proposer='Codex after reading actual results and curves')
    ledger.append(event);save(ROOT/'REVIEW_LEDGER.json',ledger);save(ROOT/'reviews'/(rid+'.json'),event)
    reviewed=set(read(ROOT/'reviewed_jobs.json',[]));reviewed.update(keys);save(ROOT/'reviewed_jobs.json',sorted(reviewed))

def main():
    record('surface_two_fold','empirical_orthogonal_hierarchical_surface',
        ['HIST_A0_AdditivePhysical','HIST_A1_OrthogonalOpen','HIST_A2_OrthogonalHierarchical'],
        'mechanism_depth','Hierarchy gating improves both weak open surfaces, but remains below W07; a convex physical-LAD/schema/pressure-coordinate child was frozen from this evidence. Complete controls test optimizer and representation, not another random seed.','HIST_A2_OrthogonalHierarchical')
    record('metric_affine_two_fold','differentiable_metric_local_affine',
        ['HIST_B0_FixedMetricAffine','HIST_B1_LearnedMetricConstant','HIST_B2_LearnedMetricAffine'],
        'reject_recipe','Differentiating through learned metric and local affine solve improves its very weak controls, but full models remain more than 1.5 local points below W07 on both folds. Retire this metric recipe; no bandwidth/seed sweep.','HIST_B2_LearnedMetricAffine')
    record('attention_equilibrium_two_fold','attention_equilibrium',
        ['MECH_A0_AttentionNoInference','MECH_A1_AttentionExactJointPC'],
        'reject_recipe','Joint inference is active; trained same-checkpoint solver/coupling cuts sharply worsen output. It does not improve the separately trained feedforward control, and both are behind W07. Retire this recipe while preserving budget for a genuinely new PC representation.','MECH_A1_AttentionExactJointPC')
    record('pair_difference_two_fold','paired_local_affine',
        ['MECH_B0_LocalAffinePointRisk','MECH_B1_LocalAffineTrueDifference'],
        'mechanism_depth','Neighbor-difference supervision consistently helps Iron and hurts Time on these reused folds; an independently trained and internally selected scalar-target child was frozen. No outer-selected head splicing. Absolute model is weak.','MECH_B1_LocalAffineTrueDifference')
    record('convex_pressure_two_fold','empirical_orthogonal_hierarchical_surface',
        ['HIST_C0_ConvexPhysicalAllFields','HIST_C1_TargetSchemaRawPressure','HIST_C2_TargetSchemaPressureCoordinates'],
        'reject_recipe','Target-schema control improves all-field convex surface. Pressure-coordinate replacement worsens that schema control on both folds and full model still loses to W07. Stop this pressure recipe; reuse lawful strong historical representation in a different full-function mechanism. C0 is a compound solver/link/selection control; its mistakenly self-named exact_control field is corrected separately.','HIST_C2_TargetSchemaPressureCoordinates')
    record('separate_pair_two_fold','paired_local_affine',
        ['MECH_C0_SeparatePointRisk','MECH_C1_SeparateIronDifferenceTimePoint'],
        'reject_recipe','Separate target optimizers and internally selected epochs remove the earlier Time harm: Time is exactly equal between these two arms. The Iron pair loss nevertheless worsens outer Iron WMAPE by 0.00032313/0.00038065 on the two reused folds, despite lower inner Iron risk. Curves show falling training risk with inner plateau and outer generalization gap. Stop this pair-supervision recipe; no neighbor-weight, seed or epoch sweep. Neither independent model beats matched W07.','MECH_C1_SeparateIronDifferenceTimePoint')
    warm_arms=['WARM_D0_FrozenSubsetFunction','WARM_D1_JointBodyControl',
        'WARM_D2_HiddenMessages','WARM_D3_DetachedIronAuxiliary','WARM_D4_JointIronSupervision']
    record('warm_hidden_function_two_fold','warm_hidden_full_function',warm_arms,
        'reject_recipe','Hidden messages before retained median heads worsen jointly trainable-body control by 0.00020027/0.00177769 local points, and the trainable controls worsen frozen 13-subset on both reused folds. Internal selection chooses 1/5 epochs, while longer training mostly reduces fit risk without selection improvement. This source recipe is rejected; do not scan its widths, learning rates or seeds. Move to a complete common hidden decoder with original median heads absent, frozen-body and trainable-body controls. That combination is not implemented by B05 and is not a claim of algorithmic novelty.','WARM_D2_HiddenMessages')
    record('warm_joint_auxiliary_two_fold','warm_hidden_full_function',warm_arms,
        'reject_recipe','Detached auxiliary and Time-only outputs are bitwise equal on both folds, confirming the gradient boundary at the deployed function. Joint Iron product supervision worsens detached control by 0.02282826/0.04020264 points. Auxiliary total fit risk falls about 0.197 to 0.094 but Time selection is worse; loss descent is not predictive improvement. Diagnose fit-only auxiliary gradient magnitude and direction before choosing a different supervision boundary. Iron output remains unchanged throughout, and these are 13 stored Time experts, not all19 W07.','WARM_D4_JointIronSupervision')
    record('common_hidden_decoder_two_fold','fit_supervised_common_hidden_decoder',
        ['DEC_E0_ScalarInformation','DEC_E1_FrozenCommonHidden','DEC_E2_JointCommonHidden'],
        'reject_recipe','Removing old exp/median heads and replacing their complete functions with a physical-linear common decoder loses before outer evaluation: frozen/joint fit Time WMAPE is about 0.0388-0.0402 versus scalar control 0.0338-0.0350. Frozen hidden loses 0.18108561/0.20069497 local points to scalar control, and thawing all bodies additionally loses 0.00487926/0.02553262. Internal selection chooses early epochs; curves do not show the proposed common representation fitting the strong function successfully. Reject this compressed physical-linear source recipe, without rank, learning-rate or seed sweep. Diagnose loss of original function/link and fit-only compression before another representation boundary. These are 13 lawful stored Time experts, not a complete19 W07 or evidence that every hidden decoder fails.','DEC_E2_JointCommonHidden')
    record('staged_rate_supervision_two_fold','staged_clamped_rate_supervision',
        ['RATE_E0_ClampedRateTimeOnly','RATE_E1_ClampedRateJoint',
         'RATE_E2_ClampedRateGuardedJoint','RATE_E3_ConstantFrozenRateJoint'],
        'reject_recipe','Rate prelearning successfully learns input variation: refit clamped fit Iron risk falls about 0.169 to 0.0546 and 0.165 to 0.0534, with rate standard deviation about0.82. It is no longer a constant nuisance. But E1 joint supervision versus E0 Time-only improves dev0 by0.01939604 points and harms dev1 by0.00730556; full E1 is below matched W07 on both folds. Time internally chooses1/3 epochs while later combined fit descent accompanies worse selection Time risk. Actual AdamW displacement guard is active but loses0.01921326/0.03419005 to E1, so first-order primary-direction protection does not protect generalization. Constant auxiliary chooses epoch0 both folds; dev1 E0 also chooses epoch0 and its small parent advantage is the preexisting frozen subset, not new learning. Retire these source recipes without seed/lr/weight scans. Diagnose supervision target mismatch and representation learning before a distinct child; no candidate or official gain claim.','RATE_E2_ClampedRateGuardedJoint')
    record('common_exp_adam_two_fold','function_preserving_common_exp_decoder',
        ['EXP_F0_FrozenFunction','EXP_F1_BlockDiagonal','EXP_F2_CrossHidden'],
        'reject_recipe','Complete13 original exp functions migrate within 0.0000212 physical units; initialization is intact. Cross-hidden loses 0.19957287/0.74355328 points to matched W07 and 0.15893301/0.72313044 to block control. Actual first-batch Adam updates raise whole-fit Time risk from 0.033351/0.034980 to 0.216961/0.171624; first-epoch deterioration reproduces formal curves. Correlated hidden directions amplify small coordinate steps into 27.44/21.64 physical Time MAE movements, despite negative full-fit directional derivative and inactive gradient clipping. Reject this diagonal-Adam recipe without seed/lr/rank scans. A fit-only complete covariance-metric direction and actual raw-risk acceptance prototype repairs the observed numerical failure, but has no query/generalization evidence. Full19 W07 function coverage is being restored as a separate lawful modeling starting point. Frozen13 dev1 advantage is preexisting, not learned gain.','EXP_F2_CrossHidden')
    record('hidden_innovation_two_fold','warm_hidden_innovation_supervision',
        ['INNOV_F0_TimeOnly','INNOV_F1_JointInnovation','INNOV_F2_DetachedInnovation','INNOV_F3_DirectIronJoint'],
        'reject_recipe','Detached auxiliary and Time-only outer predictions are bitwise identical on both reused folds. Joint innovation loses 0.00006606 points to detached on dev0; dev1 selects epoch0 and all Time arms retain the old frozen function. Innovation prelearning has only tiny fit improvement and early inner selection, despite exploratory OOF residual correlation. Direct Iron is learnable but its shared gradient is nearly orthogonal to Time; its small dev0 difference does not beat matched W07, and dev1 again chooses epoch0. Reject this innovation transfer recipe without auxiliary weight/lr/seed scans. Audit conditional support-label information and actual historical coverage before proposing another learning-information boundary; no new deployment or official benefit claim.','INNOV_F1_JointInnovation')
    record('full19_original_function_control','full_parent_function_covariance_decoder',
        ['FULL_G0_FrozenW07'],'baseline_verified',
        'Complete19 frozen function formal controls select epoch0 with no learned decoder weights or body gradients. Same-fold W07 score discrepancies are -0.00000005752/+0.00000002017, consistent with documented floating-point head migration, not gains. All4192 hidden coordinates, actual X baseline and fit-only trace calibration are present; deployment parent predictions are never a Time input. Full-model train predictions are in-fit inference, not newly claimed OOF. The two trainable control arms remain separate formal experiments, to be judged from their own complete results and curves.','FULL_G0_FrozenW07')
    record('full19_covariance_readout_two_fold','full_parent_function_covariance_decoder',
        ['FULL_G0_FrozenW07','FULL_G1_BlockCovariance','FULL_G2_CrossCovariance'],
        'reject_recipe','Restoring the actual complete19 parent function and covariance/real-risk acceptance eliminates the prior finite-step fit explosion; all accepted fit updates are nonzero and raw-fit risk descends. But block loses0.00908996/0.00651789 local points to same-fold W07, selecting4/1 steps. Cross loses0.01675943 on dev0, selects2 steps; dev1 selects0 and equals the frozen parent within floating-point migration. Cross versus block is mixed, with dev1 equality achieved by choosing the old function, not learning a better one. Later fit descent accompanies steadily worsening internal query risk; numerical stabilization did not yield generalizing signal. Reject this in-fit frozen-body decoder recipe without step/penalty/seed scans. Diagnose current-fit in-sample versus lawful row-excluding function/residual information and actual historical OOF-supervision coverage before a different training-information child. Never assume that complete19 OOF tokens or teacher capacity alignment are new without checking actual old source/results. No suitable new candidate.','FULL_G2_CrossCovariance')
    print('Reviewed',len(read(ROOT/'reviewed_jobs.json',[])),'completed jobs as family-depth events')
if __name__=='__main__':main()
