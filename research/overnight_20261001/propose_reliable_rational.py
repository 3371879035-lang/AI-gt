"""Two structural pivots authored from completed teacher/energy feedback."""
import numpy as np
from runner import ROOT,read,save,sha,now


def propose():
    ids=('C013_AttentionTeacherForceK3','C014_AttentionDistillK0','C015_AttentionTeacherForceK0',
        'C016_IndependentTeacherForceK3','C017_IndependentDistillK0')
    rows=[]
    for eid in ids:
        for fold in ('dev0','dev1','dev2'):
            path=ROOT/'results'/f'{eid}__261001__{fold}.json';record=read(path)
            if record['status']!='completed' or not record['protocol_valid']:raise ValueError('Unfinished teacher evidence')
            curve=read(record['curves_path']);steps=record['same_weights_step_ablation']
            phases=[]
            for phase,key in (('distill','distill_epochs'),('energy','energy_epochs'),('physical','epochs')):
                series=[q for q in curve['selection'] if q.get('phase')==phase]
                chosen=next(q for q in series if q['epoch']==record['selected_settings'][key])
                phases.append({'phase':phase,'selected_epoch':record['selected_settings'][key],
                    'initial_selection_objective':series[0]['selection_objective'],
                    'chosen_selection_objective':chosen['selection_objective'],
                    'last_selection_objective':series[-1]['selection_objective'],
                    'last_train_objective':series[-1].get('train_objective')})
            precursor='C001_AttentionJointPC' if 'Attention' in eid else 'C002_IndependentJointPC'
            old=read(ROOT/'results'/f'{precursor}__261001__{fold}.json')
            rows.append({'id':eid,'fold':fold,'record_sha256':sha(path),'curve_sha256':sha(record['curves_path']),
                'delta_T2':record['metrics']['score_delta_vs_same_local_parent'],
                'delta_mechanism_precursor':record['metrics']['test_full']['score']-old['metrics']['test_full']['score'],
                'precursor_id':precursor,'precursor_sha256':sha(ROOT/'results'/f'{precursor}__261001__{fold}.json'),
                'same_checkpoint_K3_minus_K0':steps['3']['metrics']['score']-steps['0']['metrics']['score'],
                'outer_metrics':record['metrics']['test_full'],'train_metrics':record['metrics']['train_full'],
                'selected_settings':record['selected_settings'],'phase_curves':phases})
    review={'created_at':now().isoformat(),'scope':'LOCAL ONLY; three reused historical dev partitions',
        'rows':rows,'conclusion':'Teacher force transfer improves the independent student over its earlier joint-PC recipe but all five recipes remain below exact local T2. Same-weight K3 is beneficial only after task/energy learning; ordinary distillation can lower energy while worsening task error. Retire unchanged recipes and test full-input shared target paths, bounded learned group reliability, and a separate rational function class.',
        'remaining_hypotheses_not_proven_causes':['Group-only target heads cannot individually observe cross-group predictors; a shared full-input function may reduce fragmentation.',
            'Uniform compatibility weights may propagate weak group predictions; candidate-dependent positive reliability may learn useful conditional forces.',
            'The prior third-order polynomial basis was strongly negative; a learned positive denominator and pair numerator change extrapolation/interaction geometry.'],
        'same_protocol_parent_comparisons':True,'official_receipts_not_inputs':True,'no_promotable_candidate_claim':True}
    save(ROOT/'C004_TEACHER_REVIEW.json',review)
    pc=dict(read(ROOT/'proposals/C004_teacher_energy.json')['experiments'][3]['config'])
    pc.update(family='reliable_energy',learn_reliability=False)
    rational={'family':'rational','rank':6,'rational':True,'origin':'parent','parent_context':True,
        'task_weights':[0,1],'max_epochs':200,'batch_size':128,'eval_every':5,'patience':35,'lr':.002,'weight_decay':.05}
    specs=[('C018_PCSharedInputUniform',{**pc},'C016_IndependentTeacherForceK3',['independent_origin','predictive_coding','control'],
                'Shared full-input target function for both direct initialization and local group deviations', ['input/shared_function']),
        ('C019_PCSharedInputReliability',{**pc,'learn_reliability':True},'C016_IndependentTeacherForceK3',['independent_origin','predictive_coding'],
                'Shared full-input target path and candidate-dependent positive group reliability inside learned energy', ['input/shared_function','energy/reliability']),
        ('C020_AttentionSharedInputReliability',{**pc,'learn_reliability':True,'attention':True},'C013_AttentionTeacherForceK3',['attention','independent_origin','predictive_coding'],
                'Attention with shared target path and candidate-dependent group reliability', ['input/shared_function','energy/reliability']),
        ('C021_RationalParentTime',dict(rational),'C007_ThirdOrderParentTime',['existing_direction','independent_function_class'],
                'Learned positive-denominator damping of pair interactions on honest parent residuals', ['function/rational_pair']),
        ('C022_RationalIndependent',{**rational,'origin':'independent','parent_context':False,'task_weights':[1,1]},'C008_ThirdOrderIndependent',['independent_origin'],
                'Independent full-target rational pair function, outside PC and teacher transfer', ['function/rational_pair']),
        ('C023_PolynomialParentControl',{**rational,'rational':False},'C007_ThirdOrderParentTime',['control','existing_direction'],
                'Matched pair polynomial removes only rational denominator', ['function/pair_control']),
        ('C024_PolynomialIndependentControl',{**rational,'rational':False,'origin':'independent','parent_context':False,'task_weights':[1,1]},'C008_ThirdOrderIndependent',['control','independent_origin'],
                'Independent matched pair polynomial removes only rational denominator', ['function/pair_control'])]
    history=[s['experiment_id'] for s in read(ROOT/'LOCAL_SUMMARY.json')['summaries'] if s['completed']]
    experiments=[]
    for i,(eid,cfg,parent,tags,edit,components) in enumerate(specs):
        experiments.append({'experiment_id':eid,'mechanism_id':eid,'family':cfg['family'],
            'parent_id':'canonical_fixed_T2_seven_network_v1','mechanism_parent_experiment':parent,
            'config':cfg,'seeds':[261001],'folds':['dev0','dev1','dev2'],'tags':tags,
            'hypothesis':'Change information paths/energy weighting where teacher transfer learned something but still trails T2; independently test rational input interactions rather than further deepening or rotating the failed network.',
            'structural_edit':edit,'component_edits':components,'observed_history_ids':history,
            'experiment_order':17+i,'priority':i,'estimated_cost_seconds':600.,
            'external_evidence_refs':['C004_TEACHER_REVIEW.json','C003_FACTOR_REVIEW.json','NEW_STRUCTURES_CHECK.json'],
            'claims_scope':'LOCAL ONLY; inner selection only; no unknown worlds or official-feedback calibration; controls are not independent research worlds'})
    save(ROOT/'proposals/C005_reliable_and_rational.json',{'batch':'C005','created_at':now().isoformat(),'experiments':experiments,
        'causal_evidence_sha256':sha(ROOT/'C004_TEACHER_REVIEW.json'),
        'source_sha256':{n:sha(ROOT/n) for n in ('reliable_energy.py','rational_models.py','teacher_energy.py','joint_pc.py')},
        'learning_changes':'Full-information energy plus learned reliability, and a separately originated rational model with two matched controls.',
        'all_prior_training_snapshots_unchanged':True,'no_seed_or_epoch_only_retry':True})
    state=read(ROOT/'SUPERVISOR_STATE.json')
    state['reviewed_jobs']=sorted(set(state['reviewed_jobs']+[eid+'__261001' for eid in ids]))
    state['reviewed_evidence_notes']=sorted(set(state.get('reviewed_evidence_notes',[])+['C004_TEACHER_REVIEW.json']))
    state['last_review_path']=str(ROOT/'C004_TEACHER_REVIEW.json')
    state['next_proposal']='C005_reliable_and_rational.json';save(ROOT/'SUPERVISOR_STATE.json',state)
    print(__import__('json').dumps({'proposal':state['next_proposal'],'new_jobs':len(experiments),'reviewed':len(ids)}))


if __name__=='__main__':propose()
