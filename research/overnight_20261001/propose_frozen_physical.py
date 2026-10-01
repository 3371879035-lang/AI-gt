"""Codex-authored learning pivot, not an automatic parameter permutation."""
from runner import ROOT,read,save,sha,now


def propose():
    review=read(ROOT/'C005_STRUCTURES_REVIEW.json')
    if len(review['rows'])!=21:raise ValueError('All seven preceding jobs must be reviewed')
    models={e['experiment_id']:e for e in read(ROOT/'proposals/C005_reliable_and_rational.json')['experiments']}
    specs=[
        ('C025_AttentionFreezeEnergyReadout','C020_AttentionSharedInputReliability','readout',['attention','predictive_coding']),
        ('C026_PCFreezeEnergyReadout','C019_PCSharedInputReliability','readout',['independent_origin','predictive_coding']),
        ('C027_AttentionFreezeEncoderTargetHeads','C020_AttentionSharedInputReliability','target_heads',['attention','predictive_coding','control']),
        ('C028_PCFreezeEncoderTargetHeads','C019_PCSharedInputReliability','target_heads',['independent_origin','predictive_coding','control'])]
    history=[r['experiment_id'] for r in read(ROOT/'LOCAL_SUMMARY.json')['summaries'] if r['completed']]
    if len(history)!=24:raise ValueError('Update the complete-prefix local summary first')
    experiments=[]
    for i,(eid,precursor,scope,tags) in enumerate(specs):
        config={**models[precursor]['config'],'family':'frozen_energy','physical_parameter_scope':scope}
        experiments.append({'experiment_id':eid,'mechanism_id':eid,'family':'frozen_energy',
            'parent_id':'canonical_fixed_T2_seven_network_v1','mechanism_parent_experiment':precursor,
            'config':config,'seeds':[261001],'folds':['dev0','dev1','dev2'],
            'tags':tags,'component_edits':['learning/physical_parameter_boundary'],
            'structural_edit':f'Physical adaptation restricted to {scope}; preserve the other learned-energy parameters exactly',
            'hypothesis':'Joint physical-label refinement improves training fit but degrades internal selection. Restrict the learner to initial candidate readout, or readout plus energy target-location heads, instead of moving the complete teacher-transferred conditional function.',
            'observed_history_ids':history,'experiment_order':24+i,'priority':i,
            'estimated_cost_seconds':600.,
            'external_evidence_refs':['C005_STRUCTURES_REVIEW.json','FROZEN_PHYSICAL_CHECK.json'],
            'claims_scope':'LOCAL ONLY; reused dev folds; no official score inputs; four configurations test two learning boundaries at Attention and independent origins, not four independent worlds'})
    proposal={'batch':'C006','created_at':now().isoformat(),'experiments':experiments,
        'review_sha256':sha(ROOT/'C005_STRUCTURES_REVIEW.json'),
        'source_sha256':{n:sha(ROOT/n) for n in ('frozen_energy.py','teacher_energy.py','reliable_energy.py','joint_pc.py')},
        'retired_unchanged_recipes':['C021_RationalParentTime','C022_RationalIndependent','C023_PolynomialParentControl','C024_PolynomialIndependentControl'],
        'not_seed_or_epoch_sweep':True,'unchanged_prior_snapshot_hashes':True,
        'review_diagnosis_is_hypothesis_not_proven_cause':True,
        'next_independent_direction_unimplemented':'A different nonlinear edge-function backbone can be considered after these controls; do not rename the previously failed fixed spline/rational recipes.'}
    save(ROOT/'proposals/C006_frozen_physical.json',proposal)
    return {'proposal':str(ROOT/'proposals/C006_frozen_physical.json'),'experiments':len(experiments)}


if __name__=='__main__':
    import json
    print(json.dumps(propose(),ensure_ascii=False))
