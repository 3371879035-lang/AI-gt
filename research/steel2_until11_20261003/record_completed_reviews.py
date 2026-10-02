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
    print('Reviewed',len(read(ROOT/'reviewed_jobs.json',[])),'completed jobs as family-depth events')
if __name__=='__main__':main()
