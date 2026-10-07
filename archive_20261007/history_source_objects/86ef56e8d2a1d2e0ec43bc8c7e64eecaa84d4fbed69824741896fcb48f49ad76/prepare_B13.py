"""Review failed contrast learning and audit fit-local function extensions."""
from pathlib import Path
import numpy as np
import runner
import summarize
ROOT=Path(__file__).resolve().parent
summarize.summarize();summary=runner.read(ROOT/'LOCAL_SUMMARY.json')
rows=[s for s in summary['summaries'] if s['experiment_id'].startswith(('S2_C059','S2_C060','S2_C061'))]
if len(rows)!=3 or not all(s['completed'] for s in rows):raise ValueError('Functional learning incomplete')
observations=[]
for path in sorted((ROOT/'results').glob('S2_C06[01]*.json'))+sorted((ROOT/'results').glob('S2_C059*.json')):
    r=runner.read(path);curve=runner.read(r['curves_path'])['selection']
    observations.append(dict(experiment=r['experiment_id'],fold=r['split'],selected_settings=r['selected_settings'],
        curve_checkpoints=[curve[0],curve[len(curve)//2],curve[-1]],same_weights_step_ablation=r['same_weights_step_ablation'],
        delta_actual_W07_parent=r['metrics']['score_delta_vs_same_local_parent']))
initials=[]
for fold in ('dev0','dev1','dev2'):
    meta=runner.read(ROOT/'data/parents_w07'/fold/'metadata.json');entries={}
    with np.load(ROOT/'data/parents_w07'/fold/'predictions.npz') as z:
        arrays={k:z[k].copy() for k in z.files}
    for trace in meta['fit_trace']:
        stage={'selection_valid':'selection','outer_valid':'refit'}.get(trace['stage'])
        if not stage:continue
        member=next(m for m in trace['detail']['outer_fit']['members'] if m.get('job',{}).get('id')=='pool_base_260975')
        directory=ROOT/'cache/w07_members'/member['identity'][:24]
        metadata=directory/'MODEL.json';checkpoint=directory/'weights.pt';provenance=runner.read(metadata)
        fit=arrays['selection_train_idx' if stage=='selection' else 'train_idx'];query=arrays['selection_valid_idx' if stage=='selection' else 'valid_idx']
        if not np.array_equal(provenance['fit_idx'],fit) or np.intersect1d(fit,query).size:raise ValueError('Warm initial fit/query scope wrong')
        if provenance['evaluation_labels_used'] or provenance['weights_sha256']!=runner.sha(checkpoint):raise ValueError('Wrong initial labels/weights')
        if provenance['source_sha256']!=runner.sha(ROOT/'parent_engine/w07/source/distribution.py'):raise ValueError('Original source differs')
        entries[stage]=dict(checkpoint_path=str(checkpoint),checkpoint_sha256=runner.sha(checkpoint),metadata_path=str(metadata),metadata_sha256=runner.sha(metadata))
        initials.append(dict(fold=fold,stage=stage,fit_rows=len(fit),query_rows=len(query),identity=member['identity'],
            weights_sha256=runner.sha(checkpoint),source_sha256=provenance['source_sha256'],query_excluded=True))
    runner.save(ROOT/'data/warm_initials'/fold/'manifest.json',entries)
recipe=runner.read(ROOT/'parent_engine/w07/W07_RECIPE.json')
roles=recipe['roles']
if 6 not in roles['base6'] or 6 not in roles['top16']:raise ValueError('Expected expert membership absent')
coefficient=.5*.3/len(roles['base6'])+.5/len(roles['top16'])
runner.save(ROOT/'B12_FEEDBACK_REVIEW.json',dict(time=runner.now().isoformat(),summaries=rows,representative_curves=observations,
    warm_initialization_audits=initials,member_coefficient=coefficient,
    diagnosis=['Actual twenty-function contrasts did not generalize: all three same-W07 parent mean deltas are negative; most folds select epoch zero or early epochs.',
        'Attention train MAE drops while internal selection worsens; independent and direct controls agree. Joint inference moves targets and lowers energy, so this is not an inert-PC implementation.',
        'Retire posthoc functional-contrast residual recipes rather than widening, deepening or adding seeds.',
        'B13 changes the learning origin: retain the actual current-fit expert channel functions and learn cross-channel attention, bilinear interactions, or attention with jointly inferred latent/target state inside that function.',
        'The warm expert is ordinary training on the exact current fit subset, not an OOF training teacher. Selection/query labels and rows are excluded from its initialization. No deployment/external weights used.',
        'Train full expert physical LAD; select epochs only by composed W07 internal selection. Exact existing membership coefficient is .5*.3/7+.5/16; no official score calibration.',
        'W07 calibration is retained from each current fit subset. This isolates the function extension; a later deployment recipe would need its own full-training OOF calibration.'],
    official_scores_used=False,historical_development_reused=True,unseen_confirmation_used=False))
experiments=[];history=[s['experiment_id'] for s in summary['summaries']]
for i,(eid,coupling,readout) in enumerate([('S2_C062_WarmChannelAttention','attention','direct'),
    ('S2_C063_WarmChannelBilinear','bilinear','direct'),('S2_C064_WarmChannelAttentionPC','attention','joint_pc')]):
    edits=['learning_origin/fit_local_frozen_channel_function','structure/'+coupling+'_channel_coupling','inference/'+readout]
    experiments.append(dict(experiment_id=eid,mechanism_id=eid,family='warm_channel_coupling',parent_id=recipe['kind'],
        parent_bundle_directory='data/parents_w07',warm_initial_directory='data/warm_initials',
        mechanism_parent_experiment='S2_C059_FunctionalAttentionJointPC',
        config=dict(family='warm_channel_coupling',coupling=coupling,readout=readout,max_epochs=120,member_coefficient=coefficient,task_weights=[0,1]),
        folds=['dev0','dev1','dev2'],seeds=[261001],hypothesis='Learning interactions inside an already fit-local expert may retain a generalizable function that posthoc residual fitting discarded.',
        structural_edit='; '.join(edits),component_edits=edits,tags=['attention' if coupling=='attention' else 'independent','warm_function_extension',readout],
        priority=i,experiment_order=62+i,estimated_cost_seconds=600,observed_history_ids=history,
        external_evidence_refs=['B12_FEEDBACK_REVIEW.json'],claims_scope='LOCAL ONLY; current-fit official-trained warm expert, not OOF training teacher; reused dev single seed; no official score reward'))
runner.save(ROOT/'proposals/B13_warm_channel_function_extension.json',dict(batch='S2_B13',created_at=runner.now().isoformat(),experiments=experiments))
state=runner.read(ROOT/'SUPERVISOR_STATE.json')
state['reviewed_jobs']=sorted(set(state['reviewed_jobs']+[p.stem for p in (ROOT/'status').glob('S2_C06[01]*.json')]+[p.stem for p in (ROOT/'status').glob('S2_C059*.json')]))
state.update(status='B13_AWAITING_TESTS',research_state='FIT_LOCAL_FUNCTION_CHANNEL_EXTENSION',latest_review='B12_FEEDBACK_REVIEW.json')
runner.save(ROOT/'SUPERVISOR_STATE.json',state)
print({'reviewed_jobs':len(state['reviewed_jobs']),'new_mechanisms':len(experiments),'coefficient':coefficient})
