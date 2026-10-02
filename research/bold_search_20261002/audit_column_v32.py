"""Rebuild complete source-bound FIT trajectories after all blind gates pass."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import sys,pickle,time
from datetime import datetime
import numpy as np
import torch
from common import ROOT,read,write,sha,metric
phase=ROOT/'column_origin_v32';snapshot=phase/'snapshot';sys.path.insert(0,str(snapshot))
from router import create
from column_model import state_hash


def audit():
    if not (phase/'REPORT.json').exists() or not read(phase/'PRE_METRIC_GATE.json')['passed']:raise ValueError('Finite phase incomplete; no waiting or truth access')
    if (phase/'AUDIT_COMPLETED.json').exists():raise RuntimeError('No repeat completed audit')
    session=read(phase/'SESSION.json');started=time.monotonic();evidence=[];summaries=[]
    for name,digest in session['sources'].items():
        if sha(snapshot/name)!=digest:raise ValueError('Changed frozen source')
    results=[read(p) for p in sorted((phase/'results').glob('*/RESULT.json'))]
    if len(results)!=len(list((phase/'jobs').glob('*.json'))):raise ValueError('Missing jobs')
    for r in results:
        out=phase/'results'/r['id'];job=read(phase/'jobs'/(r['id']+'.json'))
        if r['sources']!=session['sources'] or r['config']!=job['config'] or r['data_sha256']!=sha(job['data']):raise ValueError('Source/data/config identity')
        for name,key in [('model.pkl','model_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256')]:
            if sha(out/name)!=r[key]:raise ValueError('Artifact hash')
        d=dict(np.load(job['data'],allow_pickle=False));p=dict(np.load(out/'prediction.npz',allow_pickle=False))
        if set(d['fit_ids'])&set(d['query_ids']) or not np.array_equal(d['query_ids'],p['query_ids']):raise ValueError('Actual roles')
        model=pickle.loads((out/'model.pkl').read_bytes())
        if not np.array_equal(model.predict(d['query_x']),p['prediction']):raise ValueError('Saved inference')
        if r['stage']=='outer':
            if set(d)!={'fit_x','fit_y','fit_ids','query_x','query_ids'}:raise ValueError('Outer truth in worker')
            path=ROOT.parent/'aggressive_origin_20261002/joint_kernel_v5/metrics_only'/f"{r['fold']}.npz"
            if sha(path)!=session['metrics_only_sha256'][r['fold']]:raise ValueError('Metric reference')
            t=dict(np.load(path,allow_pickle=False))
            if not np.array_equal(t['ids'],p['query_ids']):raise ValueError('Metric row pairing')
            measured=metric(t['y'],p['prediction'])
        else:
            measured=metric(d['selection_y'],p['prediction'])
            if measured!=r['metrics']:raise ValueError('Inner metric')
        rebuilt=False
        if r['config']['method'] in ('column_compression','numerical_embedding'):
            a=create(job['config'])
            if r['config']['method']=='column_compression':a.bind_ids(d['fit_ids'],d['query_ids'])
            selection=(d['query_x'],d['selection_y']) if r['stage']=='inner' else object()
            h=a.fit(d['fit_x'],d['fit_y'],selection=selection,fixed=job['fixed_steps'],seed=job['seed'])
            curves=read(out/'CURVES.json');events=read(out/'STAGES.json')
            if sha(out/'STAGES.json')!=r['stage_events_sha256'] or h['curves']!=curves or h['stage_events']!=events or h['steps']!=r['steps']:raise ValueError('Full FIT trajectory differs '+r['id'])
            if state_hash(a.net.state_dict())!=state_hash(model.net.state_dict()) or not np.array_equal(a.predict(d['query_x']),p['prediction']):raise ValueError('Final tensors/function')
            if r['config']['method']=='column_compression':
                if not np.array_equal(a.memory_ids,model.memory_ids) or not torch.equal(a.memory_target,model.memory_target) or not np.array_equal(a.memory_x,model.memory_x):raise ValueError('FIT memory identity')
                if set(model.memory_ids)&set(d['query_ids']):raise ValueError('Query ID in memory')
                with torch.no_grad():value=model.fit_values()
                train_pred=model.decode(model.memory_x,value.detach().numpy());train_y=model.memory_y
                for offset in range(0,len(model.memory_ids),64):
                    excluded=model.memory_ids[offset:offset+64]
                    for ix in model.panel_indices(excluded):
                        if set(model.memory_ids[ix.numpy()])&set(excluded):raise ValueError('FIT query label in support')
            else:train_pred=model.predict(d['fit_x']);train_y=d['fit_y']
            chosen=next(c for c in curves if c['step']==r['steps'])
            if metric(train_y,train_pred)!=chosen['training']:raise ValueError('Selected leave-self-out FIT metric')
            if r['config']['origin']=='direct':
                blind=d['query_x'].copy();blind[:,22:]=np.nan
                if not np.array_equal(a.predict(blind),p['prediction']):raise ValueError('Parent leakage')
            elif not np.array_equal(p['prediction'][:,0],d['query_x'][:,22]):raise ValueError('Old Iron')
            summary=dict(job=r['id'],config=r['config']['id'],method=r['config']['method'],fold=r['fold'],stage=r['stage'],steps=r['steps'],curves=curves,complete_FIT_tensors_and_events_rebuilt=True,actual_updates=len(events))
            if r['config']['method']=='column_compression':
                if a.pre.digest()!=model.pre.digest():raise ValueError('FIT statistics')
                summary.update(row_gradient_norm_sum=sum(e['row_attention_gradient_norm'] for e in events),feature_gradient_norm_sum=sum(e['feature_attention_gradient_norm'] for e in events),column_gradient_norm_sum=sum(e['column_gradient_norm'] for e in events),inducing_gradient_norm_sum=sum(e['inducing_gradient_norm'] for e in events),query_scaling_gradient_norm_sum=sum(e['query_scaling_gradient_norm'] for e in events),FIT_episode_query_exposures=sum(e['query_rows'] for e in events),all_episode_support_query_roles_disjoint=True)
            summaries.append(summary);rebuilt=True
        evidence.append(dict(id=r['id'],source_data_model_prediction_hashes_valid=True,saved_inference_exact=True,complete_FIT_trajectory_rebuilt=rebuilt,recomputed_metrics=measured,result_sha256=sha(out/'RESULT.json')))
        print(dict(audited=r['id'],FIT_rebuilt=rebuilt),flush=True)
    outer=read(phase/'OUTER_REVIEW.json')
    for row in outer['rows']:
        if next(e for e in evidence if e['id']==row['job_id'])['recomputed_metrics']!=row['metrics']:raise ValueError('Outer metric')
    comparisons=[]
    for fold in ('dev0','dev1','dev2'):
        inner={s['config']:s for s in summaries if s['stage']=='inner' and s['fold']==fold};pairs=[]
        for origin in ('time','direct'):
            for am,bm,label in [('row_only','induced_column','target-aware inducing column sets'),('induced_column','length_scaling','learned support-length scaling'),('length_scaling','query_scaling','query-adaptive QASSMax gate'),('query_scaling','query_scaling_pc','same-auxiliary numerical-token PC')]:
                a,b=inner[f'C_{origin}_{am}'],inner[f'C_{origin}_{bm}'];ca,cb=a['curves'][-1],b['curves'][-1]
                if a['curves'][0]['actual_parameter_sha256']!=b['curves'][0]['actual_parameter_sha256'] or a['actual_updates']!=b['actual_updates']:raise ValueError('Pair init/exposure')
                pairs.append(dict(origin=origin,label=label,actual=a['config'],new=b['config'],initial_tensors_and_update_budget_equal=True,completed_FIT_delta=cb['training']['score']-ca['training']['score'],completed_inner_delta=cb['selection']['score']-ca['selection']['score'],new_completed_FIT=cb['training']['score'],new_completed_inner=cb['selection']['score'],new_column_state_RMS=cb['column_state_RMS'],new_PC_movement=cb['PC_movement']))
        comparisons.append(dict(fold=fold,paired=pairs,frozen_deltas_vs_strong={r['role']:r['delta_vs_actual_previous_winner'] for r in outer['rows'] if r['fold']==fold and r['role'].startswith('C_')}))
    replay=read(phase/'POLICY_REPLAY.json');policy=[dict(fold=w['fold'],static_probes=len(w['static']),learned_probes=len(w['learned']),same_terminal_best=w['static'][-1]['best']==w['learned'][-1]['best']) for w in replay['worlds']]
    write(phase/'REPRESENTATIVE_CURVES_REVIEW.json',dict(all_neural_curves=summaries,paired=comparisons,all_actual_FIT_trajectories_and_tensors_exact=True,official_scores_used=False,original689_used=False))
    write(phase/'FEEDBACK_REVIEW.json',dict(status='complete_independent_audit_pending_root_interpretation',all_checks_passed=True,completed_unique_jobs=len(results),inner_jobs=sum(r['stage']=='inner' for r in results),outer_jobs=sum(r['stage']=='outer' for r in results),failed_jobs=0,evidence=evidence,paired_comparisons=comparisons,winner_aggregates=outer['aggregates'],policy_replay=policy,scientific_promotion=False,promotion_requires_root_interpretation=True,new_submission_created=False,reused_development_folds=True,noise_floor_calibrated=False,original689_used=False,official_scores_used=False))
    write(phase/'reviewed_jobs.json',dict(reviewed=[dict(id=e['id'],result_sha256=e['result_sha256'],complete_source_bound_review=True) for e in evidence]))
    write(phase/'AUDIT_COMPLETED.json',dict(finished=datetime.now().astimezone().isoformat(),complete=True,seconds=time.monotonic()-started,no_graph_checkpoint_or_reward_changed=True))
    print(dict(complete=True,actual_unique_jobs=len(results)),flush=True)


if __name__=='__main__':
    try:audit()
    except Exception:
        import traceback
        write(phase/'AUDIT_FAILED.json',dict(traceback=traceback.format_exc()));raise
