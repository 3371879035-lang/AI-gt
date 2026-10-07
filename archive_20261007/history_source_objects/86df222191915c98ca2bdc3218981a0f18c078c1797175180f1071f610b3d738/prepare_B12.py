"""Audit actual fit-local functional contrasts before new representation learning."""
from pathlib import Path
import shutil
import numpy as np
import runner
ROOT=Path(__file__).resolve().parent
reviews=[]
for i in range(3):
    fold='dev'+str(i);jid='S2_P'+str(56+i).zfill(3)+'_ExpertFunctions_'+fold+'__261001'
    done=runner.read(ROOT/'artifacts'/jid/'DONE.json')
    if not done or done['status']!='completed' or done['kind']!='nested_functional_feature_preparation':raise ValueError('Functional representation incomplete')
    p=Path(done['feature_path']);parent=ROOT/'data/parents_w07'/fold/'predictions.npz'
    metadata=runner.read(parent.with_name('metadata.json'))
    if runner.sha(p)!=done['feature_sha256'] or runner.sha(parent)!=done['parent_prediction_sha256'] or metadata['parent_recipe_hash']!=done['parent_recipe_hash']:raise ValueError('Functional source identity differs')
    if done['deployment_models_used'] or done['query_labels_used'] or len(done['stages'])!=8:raise ValueError('Wrong teacher replay scope')
    for stage,teacher in zip(done['stages'],metadata['fit_trace']):
        if stage['canonical_identity']!=teacher['detail']['outer_fit']['canonical_fit']['identity']:raise ValueError('Wrong cached canonical teacher')
        if stage['fit_rows']!=len(teacher['fit_idx']) or stage['query_rows']!=len(teacher['eval_idx']) or not stage['only_cached_fit_local_models_used']:raise ValueError('Wrong replay rows')
    with np.load(p,allow_pickle=False) as f,np.load(parent,allow_pickle=False) as par:
        for key in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx'):
            if not np.array_equal(f[key],par[key]):raise ValueError('Functional row order differs')
        for key in ('selection_train_oof','selection_valid','outer_train_oof','outer_valid'):
            if f[key].shape[1]!=20 or not np.isfinite(f[key]).all():raise ValueError('Invalid functional features')
        train=f['outer_train_oof'].copy();singular=np.linalg.svd(train-train.mean(0),compute_uv=False)
    destination=ROOT/'data/expert_features'/fold;destination.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(p,destination/'features.npz');shutil.copyfile(ROOT/'artifacts'/jid/'DONE.json',destination/'metadata.json')
    if runner.sha(destination/'features.npz')!=done['feature_sha256']:raise ValueError('Copied feature identity differs')
    reviews.append({'job_id':jid,'fold':fold,'feature_sha256':done['feature_sha256'],'parent_recipe_hash':done['parent_recipe_hash'],
        'source_hash':done['source_hash'],'dimensions':20,'fit_stages':8,'audit':done['audit'],
        'train_feature_rank':int(np.sum(singular>1e-8)),'train_feature_std':train.std(0).tolist(),
        'only_fit_local_cached_models':True,'preparation_not_performance':True})
runner.save(ROOT/'B11_FUNCTIONAL_REPRESENTATION_REVIEW.json',{'time':runner.now().isoformat(),'folds':reviews,
    'diagnosis':['All three functional feature bundles replay eight exact row-excluding teacher stages, with canonical cache identity matched to the nested parent trace.',
        'These are twenty actual expert/baseline function contrasts, not guessed derivatives or full-deployment predictions. Raw numeric fields are excluded from the next learner to isolate new information.',
        'B12 uses each contrast as an identity-bearing token, plus observed nominal spout. Attention and independent encoders receive physical error through joint inference; amortized control isolates trajectory value.',
        'Feature preparation alone says nothing about predictive gain; compare all new children with their actual local W07 parent, not official scores or T2 deltas.'],
    'official_scores_used':False,'historical_development_reused':True,'unseen_confirmation_used':False})
history=[s['experiment_id'] for s in runner.read(ROOT/'LOCAL_SUMMARY.json')['summaries']];experiments=[]
for i,(eid,attention,readout) in enumerate([('S2_C059_FunctionalAttentionJointPC',True,'unrolled'),
    ('S2_C060_FunctionalIndependentJointPC',False,'unrolled'),('S2_C061_FunctionalAmortizedControl',True,'amortized')]):
    edits=['representation/actual_nested_expert_function_tokens','inference/'+('supervised_joint_PC' if readout=='unrolled' else 'amortized_control')]
    experiments.append({'experiment_id':eid,'mechanism_id':eid,'family':'expert_target_pc',
        'parent_id':'W07b_19_unique_members_fold_internal_calibration_v1','parent_bundle_directory':'data/parents_w07','feature_bundle_directory':'data/expert_features',
        'mechanism_parent_experiment':'S2_C050_W07AttentionUnrolledTargetPC',
        'config':{'family':'expert_target_pc','attention':attention,'readout':readout,'max_epochs':160,'task_weights':[0,1]},
        'folds':['dev0','dev1','dev2'],'seeds':[261001],
        'hypothesis':'Nested expert-function disagreements contain learned functional information absent from raw measurements and scalar parents; distinct expert tokens may teach a generalizable joint correction.',
        'structural_edit':'; '.join(edits),'component_edits':edits,'tags':['attention' if attention else 'independent','functional_representation','joint_PC' if readout=='unrolled' else 'readout_control'],
        'priority':i,'experiment_order':59+i,'estimated_cost_seconds':600,'observed_history_ids':history,
        'external_evidence_refs':['B10_FEEDBACK_REVIEW.json','B11_FUNCTIONAL_REPRESENTATION_REVIEW.json'],
        'claims_scope':'LOCAL ONLY; reused dev single seed; twenty row-excluding functional contrast tokens, no raw numerical fields or query targets; not full-paper autonomous source writing'})
runner.save(ROOT/'proposals/B12_functional_representation_learning.json',{'batch':'S2_B12','created_at':runner.now().isoformat(),'experiments':experiments})
state=runner.read(ROOT/'SUPERVISOR_STATE.json');state['reviewed_jobs']=sorted(set(state['reviewed_jobs']+[x['job_id'] for x in reviews]))
state.update(status='B12_TESTED_READY_TO_QUEUE',research_state='LEARN_FROM_FUNCTIONAL_TEACHER_CONTRASTS',latest_review='B11_FUNCTIONAL_REPRESENTATION_REVIEW.json',training_is_not_currently_running=True)
runner.save(ROOT/'SUPERVISOR_STATE.json',state)
print({'reviewed_jobs':len(state['reviewed_jobs']),'actual_new_mechanisms':len(experiments)})
