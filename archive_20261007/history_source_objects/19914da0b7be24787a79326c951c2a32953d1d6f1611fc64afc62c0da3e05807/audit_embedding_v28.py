"""Source-bound reconstruction of frozen numerical-embedding FIT trajectories."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import sys
import pickle
import time
from datetime import datetime
import numpy as np
from common import ROOT,read,write,sha,metric
phase=ROOT/'embedding_origin_v28';snapshot=phase/'snapshot'
sys.path.insert(0,str(snapshot))
from router import create
from embedding_model import state_hash


def audit():
    if not (phase/'REPORT.json').exists() or not read(phase/'PRE_METRIC_GATE.json')['passed']:
        raise ValueError('Incomplete finite phase; do not wait or read query truth')
    if (phase/'AUDIT_COMPLETED.json').exists():raise RuntimeError('No repeated completed audit')
    session=read(phase/'SESSION.json');start=time.monotonic();evidence=[];summaries=[]
    for name,digest in session['sources'].items():
        if sha(snapshot/name)!=digest:raise ValueError('Source identity')
    results=[read(p) for p in sorted((phase/'results').glob('*/RESULT.json'))]
    if len(results)!=len(list((phase/'jobs').glob('*.json'))):raise ValueError('Jobs incomplete')
    for r in results:
        out=phase/'results'/r['id'];job=read(phase/'jobs'/(r['id']+'.json'))
        if r['sources']!=session['sources'] or r['config']!=job['config'] or r['data_sha256']!=sha(job['data']):raise ValueError('Source/data/config')
        for name,key in [('model.pkl','model_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256')]:
            if sha(out/name)!=r[key]:raise ValueError('Artifact identity')
        d=dict(np.load(job['data'],allow_pickle=False));p=dict(np.load(out/'prediction.npz',allow_pickle=False))
        if set(d['fit_ids'])&set(d['query_ids']) or not np.array_equal(d['query_ids'],p['query_ids']):raise ValueError('Roles/IDs')
        model=pickle.loads((out/'model.pkl').read_bytes())
        if not np.array_equal(model.predict(d['query_x']),p['prediction']):raise ValueError('Saved inference')
        if r['stage']=='outer':
            if set(d)!={'fit_x','fit_y','fit_ids','query_x','query_ids'}:raise ValueError('Worker truth')
            path=ROOT.parent/'aggressive_origin_20261002/joint_kernel_v5/metrics_only'/f"{r['fold']}.npz"
            if sha(path)!=session['metrics_only_sha256'][r['fold']]:raise ValueError('Metric reference')
            targets=dict(np.load(path,allow_pickle=False))
            if not np.array_equal(targets['ids'],p['query_ids']):raise ValueError('Metric row pairing')
            measured=metric(targets['y'],p['prediction'])
        else:
            measured=metric(d['selection_y'],p['prediction'])
            if measured!=r['metrics']:raise ValueError('Inner metric')
        rebuilt=False
        if r['config']['method'] in ('numerical_embedding','sequential_attention'):
            a=create(job['config']);selection=(d['query_x'],d['selection_y']) if r['stage']=='inner' else object()
            h=a.fit(d['fit_x'],d['fit_y'],selection=selection,fixed=job['fixed_steps'],seed=job['seed'])
            curves=read(out/'CURVES.json');events=read(out/'STAGES.json')
            if sha(out/'STAGES.json')!=r['stage_events_sha256'] or h['curves']!=curves or h['stage_events']!=events or h['steps']!=r['steps']:
                raise ValueError('Complete actual FIT trajectory differs '+r['id'])
            if state_hash(a.net.state_dict())!=state_hash(model.net.state_dict()) or not np.array_equal(a.predict(d['query_x']),p['prediction']):raise ValueError('Final actual parameters/function')
            chosen=next(c for c in curves if c['step']==r['steps'])
            if metric(d['fit_y'],model.predict(d['fit_x']))!=chosen['training']:raise ValueError('Selected FIT metric')
            if r['config']['origin']=='direct':
                blind=d['query_x'].copy();blind[:,22:]=np.nan
                if not np.array_equal(a.predict(blind),p['prediction']):raise ValueError('Direct parent dependence')
            elif not np.array_equal(p['prediction'][:,0],d['query_x'][:,22]):raise ValueError('Old Iron')
            summary=dict(job=r['id'],config=r['config']['id'],fold=r['fold'],stage=r['stage'],steps=r['steps'],
                         curves=curves,complete_FIT_tensors_and_events_rebuilt=True,actual_updates=len(events))
            if r['config']['method']=='numerical_embedding':
                if a.pre.digest()!=model.pre.digest():raise ValueError('FIT normalizer/vocabulary')
                summary.update(frequency_gradient_norm_sum=sum(e['frequency_gradient_norm'] for e in events),
                               embedding_gradient_norm_sum=sum(e['embedding_gradient_norm'] for e in events),
                               attention_gradient_norm_sum=sum(e['attention_gradient_norm'] for e in events),
                               all_FIT_rows_exposed=sum(e['actual_FIT_rows'] for e in events),
                               energy_decreased_at_all_events=all(e['reconstruction_energy_after']<=e['reconstruction_energy_before']+1e-10 for e in events))
            summaries.append(summary);rebuilt=True
        evidence.append(dict(id=r['id'],source_data_model_prediction_hashes_valid=True,saved_inference_exact=True,
                             complete_FIT_trajectory_rebuilt=rebuilt,recomputed_metrics=measured,result_sha256=sha(out/'RESULT.json')))
        print(dict(audited=r['id'],FIT_rebuilt=rebuilt),flush=True)
    outer=read(phase/'OUTER_REVIEW.json')
    for row in outer['rows']:
        if next(e for e in evidence if e['id']==row['job_id'])['recomputed_metrics']!=row['metrics']:raise ValueError('Outer metric')
    comparisons=[]
    for fold in ('dev0','dev1','dev2'):
        inner={s['config']:s for s in summaries if s['stage']=='inner' and s['fold']==fold}
        pairs=[]
        for origin in ('time','direct'):
            fixed=inner[f'E_{origin}_fixed_periodic_mlp'];learned=inner[f'E_{origin}_learned_periodic_mlp']
            attention=inner[f'E_{origin}_learned_periodic_attention'];pc=inner[f'E_{origin}_learned_periodic_attention_pc']
            for a,b,label in [(fixed,learned,'actual frozen-vs-trained frequency'),(attention,pc,'actual same-auxiliary attention-vs-latent-PC')]:
                ca,cb=a['curves'][-1],b['curves'][-1]
                if a['curves'][0]['actual_parameter_sha256']!=b['curves'][0]['actual_parameter_sha256']:raise ValueError('Actual paired initial tensors')
                if a['actual_updates']!=b['actual_updates']:raise ValueError('Actual paired budget')
                if a['curves'][0]['preprocessing_sha256']!=b['curves'][0]['preprocessing_sha256']:raise ValueError('Actual paired FIT statistics')
                pairs.append(dict(origin=origin,label=label,actual=a['config'],new=b['config'],
                                  initial_tensors_and_update_budget_equal=True,
                                  completed_FIT_delta=cb['training']['score']-ca['training']['score'],
                                  completed_inner_delta=cb['selection']['score']-ca['selection']['score'],
                                  new_completed_FIT=cb['training']['score'],new_completed_inner=cb['selection']['score']))
        comparisons.append(dict(fold=fold,paired=pairs,
            frozen_deltas_vs_strong={r['role']:r['delta_vs_actual_previous_winner'] for r in outer['rows'] if r['fold']==fold and r['role'].startswith('E_')}))
    replay=read(phase/'POLICY_REPLAY.json')
    policy=[dict(fold=w['fold'],static_probes=len(w['static']),learned_probes=len(w['learned']),same_terminal_best=w['static'][-1]['best']==w['learned'][-1]['best']) for w in replay['worlds']]
    write(phase/'REPRESENTATIVE_CURVES_REVIEW.json',dict(all_neural_curves=summaries,paired=comparisons,
          all_actual_FIT_trajectories_and_tensors_exact=True,official_scores_used=False,original689_used=False))
    write(phase/'FEEDBACK_REVIEW.json',dict(status='complete_independent_audit_pending_root_interpretation',all_checks_passed=True,
          completed_unique_jobs=len(results),inner_jobs=sum(r['stage']=='inner' for r in results),outer_jobs=sum(r['stage']=='outer' for r in results),
          failed_jobs=0,evidence=evidence,paired_comparisons=comparisons,winner_aggregates=outer['aggregates'],policy_replay=policy,
          scientific_promotion=False,promotion_requires_root_interpretation=True,new_submission_created=False,
          reused_development_folds=True,noise_floor_calibrated=False,original689_used=False,official_scores_used=False))
    write(phase/'reviewed_jobs.json',dict(reviewed=[dict(id=e['id'],result_sha256=e['result_sha256'],complete_source_bound_review=True) for e in evidence]))
    write(phase/'AUDIT_COMPLETED.json',dict(finished=datetime.now().astimezone().isoformat(),complete=True,
          seconds=time.monotonic()-start,no_graph_checkpoint_or_reward_changed=True))
    print(dict(complete=True,actual_unique_jobs=len(results)),flush=True)


if __name__=='__main__':
    try:audit()
    except Exception:
        import traceback
        write(phase/'AUDIT_FAILED.json',dict(traceback=traceback.format_exc()));raise
