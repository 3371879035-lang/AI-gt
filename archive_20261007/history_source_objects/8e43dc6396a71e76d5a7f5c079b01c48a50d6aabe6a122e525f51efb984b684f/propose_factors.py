"""Feedback-authored factor geometry intervention with an explicit control."""
from runner import ROOT,read,save,sha,now
def propose():
    source=read(ROOT/'proposals/C001_initial_mechanisms.json')['experiments']
    base=dict(source[0]['config']);base.update(family='factor_pc',factor_basis='common_contrast',scale_factors=True,factor_scale_floor=.1)
    specs=[('C010_AttentionFactorBalanced',{**base},'C001_AttentionJointPC',['attention','predictive_coding','independent_origin']),
        ('C011_AttentionRotationControl',{**base,'scale_factors':False},'C001_AttentionJointPC',['attention','control','independent_origin']),
        ('C012_AttentionFactorParentTime',{**base,'origin':'parent','task_weights':[0,1],'parent_context':True},'C004_AttentionParentTime',['attention','predictive_coding','existing_direction'])]
    history=[e['experiment_id'] for e in read(ROOT/'LOCAL_SUMMARY.json')['summaries'] if e['completed']]
    experiments=[]
    for i,(eid,cfg,parent,tags) in enumerate(specs):
        experiments.append({'experiment_id':eid,'mechanism_id':eid,'parent_id':'canonical_fixed_T2_seven_network_v1','mechanism_parent_experiment':parent,
            'family':'factor_pc','config':cfg,'seeds':[261001],'folds':['dev0','dev1','dev2'],
            'hypothesis':'PC K3 has positive same-weight task signal yet loses to T2; train-only common/contrast factor scaling changes target-conditioned energy geometry. Rotation alone is a control, not a claimed new learning mechanism.',
            'structural_edit':'Invertible train-only common/contrast target coordinates with factor-variance balance' if cfg['scale_factors'] else 'Invertible unscaled rotation control',
            'component_edits':['target/energy_geometry']+(['input/honest_OOF_parent_context'] if cfg.get('parent_context') else []),
            'tags':tags,'priority':i,'experiment_order':i+9,'estimated_cost_seconds':700.,'observed_history_ids':history,
            'external_evidence_refs':['FIRST_BATCH_REVIEW.json','LOCAL_SUMMARY.json','factor tests actual training logtarget correlation=.542917, residual correlation=.349428; not extreme collinearity'],
            'claims_scope':'LOCAL ONLY; same canonical parent/protocol; no unseen-world validation; do not claim fixed transform itself is full Dream-RSI or a proven gain'})
    save(ROOT/'proposals/C003_target_factor_geometry.json',{'batch':'C003','created_at':now().isoformat(),'experiments':experiments,
        'causal_evidence_hash':sha(ROOT/'FIRST_BATCH_REVIEW.json'),'module_hash':sha(ROOT/'factor_pc.py'),
        'tests':'6 target-coordinate tests and 55 combined checks passed; actual short-fit parent fallback, not a model efficacy claim'})
    state=read(ROOT/'SUPERVISOR_STATE.json')
    for eid in ('C007_ThirdOrderParentTime','C008_ThirdOrderIndependent','C009_AdditiveParentControl'):
        if all((ROOT/'results'/f'{eid}__261001__{f}.json').exists() for f in ('dev0','dev1','dev2')):state['reviewed_jobs'].append(eid+'__261001')
    for f in ('dev0','dev1','dev2'):
        if (ROOT/'artifacts'/f'W07b_baseline_{f}'/'DONE.json').exists():state['reviewed_jobs'].append('W07b_baseline_'+f)
    state['reviewed_jobs']=sorted(set(state['reviewed_jobs']));state['next_proposal']='C003_target_factor_geometry.json';save(ROOT/'SUPERVISOR_STATE.json',state)
    print(__import__('json').dumps({'proposal':'C003_target_factor_geometry.json','new_mechanisms':len(experiments)}))
if __name__=='__main__':propose()
