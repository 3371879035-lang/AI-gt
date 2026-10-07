"""Codex-authored learning-mechanism pivot after reading genuine local evidence."""
from pathlib import Path
import numpy as np
from runner import ROOT,read,save,sha,now


def propose():
    reviewed=[];rows=[]
    for eid in ('C010_AttentionFactorBalanced','C011_AttentionRotationControl','C012_AttentionFactorParentTime'):
        for fold in ('dev0','dev1','dev2'):
            path=ROOT/'results'/f'{eid}__261001__{fold}.json'
            r=read(path);curve=read(r['curves_path'])
            if not r['protocol_valid'] or r['status']!='completed':raise ValueError('Incomplete geometry evidence')
            k=r['same_weights_step_ablation']
            selected=next((q for q in curve['selection'] if q.get('epoch')==r['selected_epochs']),{})
            def compact(q):return {n:v for n,v in q.items() if n in ('epoch','train_objective','train','selection','selection_objective')}
            rows.append({'id':eid,'fold':fold,'record_sha256':sha(path),'curve_sha256':sha(r['curves_path']),
                'delta_T2':r['metrics']['score_delta_vs_same_local_parent'],
                'same_checkpoint_K3_minus_K0':k['3']['metrics']['score']-k['0']['metrics']['score'],
                'trained_epochs':r['selected_epochs'],'chosen_curve':compact(selected),
                'last_curve':compact(curve['selection'][-1]),'outer':r['metrics']['test_full']})
        reviewed.append(eid+'__261001')
    review={'created_at':now().isoformat(),'scope':'LOCAL ONLY; reused historical folds',
        'rows':rows,'conclusion':'Balanced factors and rotation fail to improve the same local T2. K3 still improves independent models with identical weights, but the learned conditional function generalizes poorly. Retire these recipes and change energy supervision, preserving inference-step controls.',
        'proposal_not_proven_gain':True,'no_official_scores_used':True}
    save(ROOT/'C003_FACTOR_REVIEW.json',review)
    base=dict(read(ROOT/'proposals/C001_initial_mechanisms.json')['experiments'][0]['config'])
    base.update(family='teacher_energy',heads=2,origin='independent',parent_context=False,task_weights=[1,1],
        max_distill_epochs=100,max_energy_epochs=80,max_epochs=60,weight_decay=.01,
        patience=25,min_epochs=10,candidate_perturbation=.5,direct_loss_weight=.25,
        force_retention_weight=.01,target_step_size=.2,latent_step_size=.2,teacher_mode='force')
    # These are supervised-energy interventions and necessary controls, not five
    # independent worlds or five unrelated structural discoveries.
    specs=[('C013_AttentionTeacherForceK3',{},'C001_AttentionJointPC',True,False),
        ('C014_AttentionDistillK0',{'teacher_mode':'distill','target_steps':0,'max_energy_epochs':0},'C001_AttentionJointPC',True,True),
        ('C015_AttentionTeacherForceK0',{'target_steps':0},'C001_AttentionJointPC',True,True),
        ('C016_IndependentTeacherForceK3',{'attention':False},'C002_IndependentJointPC',False,False),
        ('C017_IndependentDistillK0',{'attention':False,'teacher_mode':'distill','target_steps':0,'max_energy_epochs':0},'C002_IndependentJointPC',False,True)]
    history=[s['experiment_id'] for s in read(ROOT/'LOCAL_SUMMARY.json')['summaries'] if s['completed']]
    experiments=[]
    for i,(eid,override,parent,attention,control) in enumerate(specs):
        cfg={**base,**override}
        experiments.append({'experiment_id':eid,'mechanism_id':eid,'family':'teacher_energy',
            'parent_id':'canonical_fixed_T2_seven_network_v1','mechanism_parent_experiment':parent,
            'config':cfg,'seeds':[261001],'folds':['dev0','dev1','dev2'],
            'hypothesis':'Same-checkpoint PC steps help, while noisy-label conditional learning and factor rotation fail. Honest OOF-teacher energy-force supervision may transfer a smoother conditional function before true-label refinement; ordinary distillation and zero-step controls test whether it adds any actual learning/inference benefit.',
            'structural_edit':'Teacher-centered partial energy-force supervision and bounded candidate-target-dependent cross-target precision' if not control else 'Matched distillation or force-trained zero-step control',
            'component_edits':['training/teacher_energy_force','energy/cross_target_precision'],
            'tags':(['attention'] if attention else [])+['independent_origin']+(['control'] if control else ['predictive_coding']),
            'priority':i,'experiment_order':12+i,'estimated_cost_seconds':600.,'observed_history_ids':history,
            'external_evidence_refs':['C003_FACTOR_REVIEW.json','FIRST_BATCH_REVIEW.json','TEACHER_ENERGY_NOTE.txt: old B006 output distillation six recipes all negative'],
            'claims_scope':'LOCAL ONLY; one historical protocol, not independent worlds; teacher derivatives are not available; target solver probes are not extra observations; no efficacy claim before real results'})
    save(ROOT/'proposals/C004_teacher_energy.json',{'batch':'C004','created_at':now().isoformat(),
        'experiments':experiments,'causal_evidence_sha256':sha(ROOT/'C003_FACTOR_REVIEW.json'),
        'teacher_module_sha256':sha(ROOT/'teacher_energy.py'),'integration_evidence':'TEACHER_ENERGY_INTEGRATION.json',
        'learned_function_targets_are_only_canonical_fold_local_predictions':True,
        'scalers_and_all_phase_choices_are_training_or_inner_selection_only':True,
        'broadening':'Attention and independent encoder branches plus necessary controls; not merely more seeds or training epochs'})
    state=read(ROOT/'SUPERVISOR_STATE.json')
    state['reviewed_jobs']=sorted(set(state['reviewed_jobs']+reviewed))
    state['reviewed_evidence_notes']=sorted(set(state.get('reviewed_evidence_notes',[])+['C003_FACTOR_REVIEW.json','TEACHER_ENERGY_NOTE.txt']))
    state['last_review_path']=str(ROOT/'C003_FACTOR_REVIEW.json')
    state['next_proposal']='C004_teacher_energy.json';save(ROOT/'SUPERVISOR_STATE.json',state)
    print(__import__('json').dumps({'reviewed':reviewed,'proposal':'C004_teacher_energy.json','jobs':len(experiments)}))


if __name__=='__main__':propose()
