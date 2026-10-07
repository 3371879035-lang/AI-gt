"""Independent source-bound replay of all new FIT neural training and blind refits."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys
import pickle
import time
from datetime import datetime
import numpy as np
from common import ROOT,read,write,sha,metric
phase=ROOT/'channel_origin_v26';snapshot=phase/'snapshot';sys.path.insert(0,str(snapshot))
from router import create
from sequential_model import state_hash

def audit():
    if not (phase/'REPORT.json').exists() or not read(phase/'PRE_METRIC_GATE.json')['passed']:
        raise ValueError('Complete pre-truth blind gate required; do not wait here')
    if (phase/'AUDIT_COMPLETED.json').exists():raise RuntimeError('Already audited; no repeated training')
    session=read(phase/'SESSION.json');evidence=[];summaries=[];comparisons=[];start=time.monotonic()
    for n,h in session['sources'].items():
        if sha(snapshot/n)!=h:raise ValueError('Frozen source hash')
    records=[read(p) for p in sorted((phase/'results').glob('*/RESULT.json'))]
    if len(records)!=len(list((phase/'jobs').glob('*.json'))):raise ValueError('Incomplete actual jobs')
    for r in records:
        out=phase/'results'/r['id'];j=read(phase/'jobs'/(r['id']+'.json'));plan=session['plans'][r['fold']]
        if r['sources']!=session['sources'] or r['config']!=j['config'] or r['data_sha256']!=sha(j['data']):raise ValueError('Bound job identity')
        for name,key in [('model.pkl','model_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256')]:
            if sha(out/name)!=r[key]:raise ValueError('Saved artifact identity')
        curves=read(out/'CURVES.json');d=dict(np.load(j['data'],allow_pickle=False));p=dict(np.load(out/'prediction.npz',allow_pickle=False))
        if set(d['fit_ids'])&set(d['query_ids']) or not np.array_equal(d['query_ids'],p['query_ids']):raise ValueError('Row identity')
        m=pickle.loads((out/'model.pkl').read_bytes())
        if not np.array_equal(m.predict(d['query_x']),p['prediction']):raise ValueError('Saved inference')
        if r['stage']=='outer':
            if set(d)!={'fit_x','fit_y','fit_ids','query_x','query_ids'}:raise ValueError('Outer target leakage')
            path=phase.parents[1]/'aggressive_origin_20261002/joint_kernel_v5/metrics_only'/f"{r['fold']}.npz"
            if sha(path)!=session['metrics_only_sha256'][r['fold']]:raise ValueError('Metric identity')
            target=dict(np.load(path,allow_pickle=False))
            if not np.array_equal(target['ids'],p['query_ids']):raise ValueError('Metric row identity')
            measured=metric(target['y'],p['prediction'])
        else:
            measured=metric(d['selection_y'],p['prediction'])
            if measured!=r['metrics']:raise ValueError('Recorded inner metric')
        rebuilt=False
        if r['config']['method'] in ('sequential_attention','channel_normalization'):
            if sha(out/'STAGES.json')!=r['stage_events_sha256']:raise ValueError('Event identity')
            selection=(d['query_x'],d['selection_y']) if r['stage']=='inner' else object()
            a=create(j['config']);history=a.fit(d['fit_x'],d['fit_y'],selection=selection,fixed=j['fixed_steps'],seed=j['seed'])
            if history['curves']!=curves or history['stage_events']!=read(out/'STAGES.json') or history['steps']!=r['steps']:
                raise ValueError('Full actual FIT trajectory not exact '+r['id'])
            if state_hash(m.net.state_dict())!=state_hash(a.net.state_dict()) or not np.array_equal(a.predict(d['query_x']),p['prediction']):
                raise ValueError('Rebuilt learned function not exact')
            if r['config']['origin']=='time' and not np.array_equal(p['prediction'][:,0],d['query_x'][:,22]):raise ValueError('Iron preservation')
            if r['config']['origin']=='direct':
                q=d['query_x'].copy();q[:,22:]=np.nan
                if not np.array_equal(a.predict(q),p['prediction']):raise ValueError('Parent slot used')
            chosen=next(c for c in curves if c['step']==r['steps'])
            if metric(d['fit_y'],m.predict(d['fit_x']))!=chosen['training']:raise ValueError('Selected FIT metric')
            events=history['stage_events'];rebuilt=True
            summaries.append(dict(job=r['id'],fold=r['fold'],stage=r['stage'],config=r['config']['id'],chosen_step=r['steps'],
                curves=curves,complete_FIT_trajectory_exact=True,actual_exposure=len(events),
                total_mask_gradient_norm=sum(e['mask_gradient_norm'] for e in events),
                total_shared_gradient_norm=sum(e['shared_gradient_norm'] for e in events),
                network_state_exact=True,private_weights_not_published=True))
        evidence.append(dict(id=r['id'],stage=r['stage'],fold=r['fold'],steps=r['steps'],
            source_data_model_prediction_hashes_valid=True,saved_inference_exact=True,
            complete_actual_FIT_training_rebuilt=rebuilt,recomputed_metrics=measured,result_sha256=sha(out/'RESULT.json')))
        print(dict(audited=r['id'],full_FIT_rebuilt=rebuilt),flush=True)
    outer=read(phase/'OUTER_REVIEW.json')
    for row in outer['rows']:
        actual=next(e for e in evidence if e['id']==row['job_id'])
        if actual['recomputed_metrics']!=row['metrics']:raise ValueError('Reported outer metric')
    for fold in ('dev0','dev1','dev2'):
        inner={s['config']:s for s in summaries if s['fold']==fold and s['stage']=='inner'}
        parent=max(r['metrics']['score'] for r in records if r['fold']==fold and r['stage']=='inner' and r['config']['method'] in ('honest_forest','t2_control'))
        pairs=[]
        for origin in ('time','direct'):
            names=[f'S_{origin}_uniform',f'S_{origin}_sparse',f'N_{origin}_uniform_processing',f'N_{origin}_sparse_processing',f'N_{origin}_sparse_all']
            values={n:inner[n] for n in names}
            if len({s['curves'][0]['initial_parameter_sha256'] for s in values.values()})!=1:
                raise ValueError('Actual common parameter initialization')
            for mode in ('uniform','sparse'):
                old=phase.parent/'sequential_origin_v25/results'/f'inner_S_{origin}_{mode}_{fold}'
                now=phase/'results'/f'inner_S_{origin}_{mode}_{fold}'
                if read(old/'CURVES.json')!=read(now/'CURVES.json') or read(old/'STAGES.json')!=read(now/'STAGES.json'):
                    raise ValueError('Old LN full trajectory changed')
            def score(name):return values[name]['curves'][-1]['selection']['score']
            pairs.append(dict(origin=origin,actual_paired_linear_affine_initialization=True,
                completed_inner_scores={k:s['curves'][-1]['selection']['score'] for k,s in values.items()},
                completed_FIT_scores={k:s['curves'][-1]['training']['score'] for k,s in values.items()},
                chosen_steps={k:s['chosen_step'] for k,s in values.items()},
                uniform_processing_minus_actual_LN=score(f'N_{origin}_uniform_processing')-score(f'S_{origin}_uniform'),
                sparse_processing_minus_actual_LN=score(f'N_{origin}_sparse_processing')-score(f'S_{origin}_sparse'),
                sparse_all_minus_processing=score(f'N_{origin}_sparse_all')-score(f'N_{origin}_sparse_processing')))
        comparisons.append(dict(fold=fold,strong_actual_inner=parent,paired=pairs,
            deltas_vs_strong={row['role']:row['delta_vs_actual_previous_winner'] for row in outer['rows'] if row['fold']==fold and row['role'].startswith(('S_','N_'))}))
    replay=read(phase/'POLICY_REPLAY.json');policy=[]
    for w in replay['worlds']:
        policy.append(dict(fold=w['fold'],static_probes=len(w['static']),learned_probes=len(w['learned']),same_terminal_best=w['static'][-1]['best']==w['learned'][-1]['best']))
    write(phase/'REPRESENTATIVE_CURVES_REVIEW.json',dict(all_new_neural_curves=summaries,paired=comparisons,
        full_FIT_reconstruction=True,query_outer_labels_not_used_by_refit=True,original689_used=False,official_score_used=False))
    write(phase/'FEEDBACK_REVIEW.json',dict(status='complete_independent_local_review',all_checks_passed=True,completed_unique_jobs=len(records),
        inner_jobs=sum(r['stage']=='inner' for r in records),outer_jobs=sum(r['stage']=='outer' for r in records),failed_jobs=0,
        evidence=evidence,paired_comparisons=comparisons,winner_aggregates=outer['aggregates'],policy_replay=policy,
        complete_actual_FIT_states_audited_without_selection_or_reward_changes=True,
        scientific_promotion=False,promotion_requires_root_interpretation=True,official_score_used=False,new_submission_created=False,
        reused_development_folds=True,original689_not_exploration_reward=True,noise_floor_calibrated=False))
    write(phase/'reviewed_jobs.json',dict(reviewed=[dict(id=e['id'],result_sha256=e['result_sha256'],complete_source_bound_review=True) for e in evidence]))
    write(phase/'AUDIT_COMPLETED.json',dict(finished=datetime.now().astimezone().isoformat(),complete=True,no_checkpoint_selection_changed=True,seconds=time.monotonic()-start))
    print(dict(audit_complete=True,actual_unique_jobs=len(records),paired=comparisons))

if __name__=='__main__':
    try:audit()
    except Exception:
        import traceback
        write(phase/'AUDIT_FAILED.json',dict(traceback=traceback.format_exc()))
        raise
