"""Audit the completed nested W07 origin; train inference with actual feedback."""
from pathlib import Path
import shutil
import numpy as np
import runner
from nested_w07_worker import validate_trace

ROOT = Path(__file__).resolve().parent
observations = []
for i in range(3):
    fold = 'dev'+str(i); jid = 'S2_P'+str(47+i).zfill(3)+'_NestedW07_'+fold+'__261001'
    done = runner.read(ROOT/'artifacts'/jid/'DONE.json')
    if not done or done['status'] != 'completed': raise ValueError('Nested W07 incomplete')
    p, m = Path(done['prediction_path']), Path(done['metadata_path'])
    if runner.sha(p) != done['prediction_sha256'] or runner.sha(m) != done['metadata_sha256']: raise ValueError('Preparation changed')
    metadata = runner.read(m)
    with np.load(p, allow_pickle=False) as a: arrays = {k:a[k].copy() for k in a.files}
    audit = validate_trace(metadata, arrays)
    if audit['stage_count'] != 8: raise ValueError('Missing nested teacher stage')
    for key in ('selection_train_oof', 'selection_valid_pred', 'train_oof', 'valid_pred'):
        if not np.isfinite(arrays[key]).all() or (arrays[key] <= 0).any(): raise ValueError('Invalid teacher prediction')
    with np.load(ROOT/'data/parents'/fold/'predictions.npz', allow_pickle=False) as t2:
        for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx'):
            if not np.array_equal(t2[k], arrays[k]): raise ValueError('Changed development partition')
    previous = runner.read(ROOT/'artifacts'/('W07b_baseline_'+fold)/'DONE.json')
    with np.load(previous['prediction_path'], allow_pickle=False) as old:
        if not np.array_equal(old['valid_pred'], arrays['valid_pred']): raise ValueError('Unexplained W07 recipe discrepancy')
    destination = ROOT/'data/parents_w07'/fold; destination.mkdir(parents=True, exist_ok=True)
    # Preserve exact source bytes instead of reserializing npz under an old hash.
    target = destination/'predictions.npz'; shutil.copyfile(p, target)
    if metadata['prediction_sha256'] != runner.sha(target): raise ValueError('Metadata prediction identity differs')
    shutil.copyfile(m, destination/'metadata.json')
    observations.append({'job_id':jid,'fold':fold,'audit':audit,'parent_recipe_hash':metadata['parent_recipe_hash'],
        'prediction_sha256':runner.sha(target),'metadata_sha256':runner.sha(m),
        'same_fold_old_W07_outer_predictions_exactly_equal':True,'nested_fit_calls':metadata['fit_count'],
        'wall_seconds':done['wall_seconds'],'training_rows':len(arrays['train_idx']),
        'query_rows':len(arrays['valid_idx']),'preparation_not_candidate_performance':True})

runner.save(ROOT/'B08_PARENT_PREPARATION_REVIEW.json', {'time':runner.now().isoformat(), 'folds':observations,
    'diagnosis':['The missing W07 nested contract is now rebuilt in isolation; all eight teacher calls per fold and each fit-only calibration audited.',
        'Outer W07 predictions equal the prior separately rebuilt reference exactly in all three folds. This is preparation/reproduction, not a new performance gain.',
        'B07 lowered energy but failed actual error. Change training feedback itself: differentiate the physical LAD error through the joint K3 inference trajectory.',
        'Keep Attention and independent encoders parallel, and an amortized Attention LAD control. All use lawful W07 OOF/selection teachers, not deployment weights.',
        'PC still jointly infers both unknown targets; actual Iron is auxiliary training supervision only and query Iron is never supplied. Output Iron remains parent.'],
    'outer_query_labels_used_for_fit':False,'official_scores_used':False,'historical_development_reused':True})

history = [s['experiment_id'] for s in runner.read(ROOT/'LOCAL_SUMMARY.json')['summaries']]
experiments = []
for i, (eid, attention, readout) in enumerate([
    ('S2_C050_W07AttentionUnrolledTargetPC', True, 'unrolled'),
    ('S2_C051_W07IndependentUnrolledTargetPC', False, 'unrolled'),
    ('S2_C052_W07AttentionAmortizedLADControl', True, 'amortized')]):
    edits = ['parent_origin/nested_W07', 'supervision/'+('physical_LAD_through_joint_K3' if readout=='unrolled' else 'amortized_joint_LAD_control')]
    experiments.append({'experiment_id':eid,'mechanism_id':eid,'family':'unrolled_target_pc',
        'parent_id':'W07b_19_unique_members_fold_internal_calibration_v1','parent_bundle_directory':'data/parents_w07',
        'mechanism_parent_experiment':'S2_C044_AttentionJointDensityPC',
        'config':{'family':'unrolled_target_pc','attention':attention,'readout':readout,'max_epochs':160,'task_weights':[0,1]},
        'folds':['dev0','dev1','dev2'],'seeds':[261001],
        'hypothesis':'When learned energy descent fails to improve duration, physical error through the K3 inference graph may train a useful joint update. Matched W07 teachers change the modeling origin without full deployment leakage.',
        'structural_edit':'; '.join(edits),'component_edits':edits,
        'tags':['attention' if attention else 'independent','joint_PC' if readout=='unrolled' else 'direct_inference_control'],
        'priority':i,'experiment_order':50+i,'estimated_cost_seconds':600,
        'observed_history_ids':history,'external_evidence_refs':['B07_FEEDBACK_REVIEW.json','B08_PARENT_PREPARATION_REVIEW.json'],
        'claims_scope':'LOCAL ONLY; reused dev and single seed; physical inference feedback with lawful nested W07 origin; finite Codex-designed mechanism, not full-paper system'})
runner.save(ROOT/'proposals/B09_W07_unrolled_target_feedback.json',{'batch':'S2_B09','created_at':runner.now().isoformat(),'experiments':experiments})
state = runner.read(ROOT/'SUPERVISOR_STATE.json')
state['reviewed_jobs'] = sorted(set(state['reviewed_jobs']+[o['job_id'] for o in observations]))
state.update(status='B09_TESTED_READY_TO_QUEUE',research_state='PHYSICAL_FEEDBACK_THROUGH_JOINT_INFERENCE',
             latest_review='B08_PARENT_PREPARATION_REVIEW.json',training_is_not_currently_running=True)
runner.save(ROOT/'SUPERVISOR_STATE.json', state)
print({'reviewed_jobs':len(state['reviewed_jobs']),'preparation_folds_audited':3,'new_mechanisms':len(experiments)})
