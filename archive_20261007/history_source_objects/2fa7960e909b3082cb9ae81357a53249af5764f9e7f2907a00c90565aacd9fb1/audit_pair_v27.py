"""Independent source-bound audit of actual paired FIT risk trajectories."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import sys
import pickle
import time
from datetime import datetime
import numpy as np
from common import ROOT, read, write, sha, metric
phase=ROOT/'pair_origin_v27'
snapshot=phase/'snapshot'
sys.path.insert(0,str(snapshot))
from router import create
from pair_model import tensor_hash


def audit():
    if not (phase/'REPORT.json').exists() or not read(phase/'PRE_METRIC_GATE.json')['passed']:
        raise ValueError('All blind outputs/source/old controls must pass before truth; no wait here')
    if (phase/'AUDIT_COMPLETED.json').exists():
        raise RuntimeError('Already audited, no repeated training')
    session=read(phase/'SESSION.json')
    evidence=[];summaries=[];comparisons=[];started=time.monotonic()
    for name,digest in session['sources'].items():
        if sha(snapshot/name)!=digest:raise ValueError('Snapshot source identity')
    records=[read(p) for p in sorted((phase/'results').glob('*/RESULT.json'))]
    if len(records)!=len(list((phase/'jobs').glob('*.json'))):raise ValueError('Actual jobs incomplete')
    for r in records:
        out=phase/'results'/r['id'];job=read(phase/'jobs'/(r['id']+'.json'));plan=session['plans'][r['fold']]
        if r['sources']!=session['sources'] or r['config']!=job['config'] or r['data_sha256']!=sha(job['data']):
            raise ValueError('Actual source/data/config binding')
        for name,key in [('model.pkl','model_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256')]:
            if sha(out/name)!=r[key]:raise ValueError('Private artifact hash')
        curves=read(out/'CURVES.json');d=dict(np.load(job['data'],allow_pickle=False));p=dict(np.load(out/'prediction.npz',allow_pickle=False))
        if set(d['fit_ids'])&set(d['query_ids']) or not np.array_equal(d['query_ids'],p['query_ids']):raise ValueError('Role IDs')
        m=pickle.loads((out/'model.pkl').read_bytes())
        if not np.array_equal(m.predict(d['query_x']),p['prediction']):raise ValueError('Saved inference changed')
        if r['stage']=='outer':
            if set(d)!={'fit_x','fit_y','fit_ids','query_x','query_ids'}:raise ValueError('Outer worker truth')
            path=phase.parents[1]/'aggressive_origin_20261002/joint_kernel_v5/metrics_only'/f"{r['fold']}.npz"
            if sha(path)!=session['metrics_only_sha256'][r['fold']]:raise ValueError('Metric source identity')
            target=dict(np.load(path,allow_pickle=False))
            if not np.array_equal(target['ids'],p['query_ids']):raise ValueError('Metric row identity')
            measured=metric(target['y'],p['prediction'])
        else:
            measured=metric(d['selection_y'],p['prediction'])
            if measured!=r['metrics']:raise ValueError('Recorded inner metric')
        rebuilt=False
        if r['config']['method'] in ('warm_t2','pair_warm','sequential_attention','pair_direct'):
            selection=(d['query_x'],d['selection_y']) if r['stage']=='inner' else object()
            a=create(job['config'])
            warm=r['config']['method'] in ('warm_t2','pair_warm')
            if warm:
                if sha(job['context'])!=job['context_sha256']:raise ValueError('Actual same-FIT capsule')
                a.bind_context(job['context'],job['context_sha256'])
                if a.capsule['audit_binding']['data_sha256']!=sha(job['data']) or a.capsule['audit_binding']['query_truth_present']:
                    raise ValueError('Capsule data/truth boundary')
            history=a.fit(d['fit_x'],d['fit_y'],selection=selection,fixed=job['fixed_steps'],seed=job['seed'])
            if history['curves']!=curves or history['steps']!=r['steps']:
                raise ValueError('Full FIT checkpoint trajectory differs '+r['id'])
            events=history.get('stage_events',[])
            if 'stage_events' in history:
                if sha(out/'STAGES.json')!=r['stage_events_sha256'] or events!=read(out/'STAGES.json'):
                    raise ValueError('All actual FIT interpolation/optimizer events differ')
            if warm:
                if tensor_hash(a.models)!=tensor_hash(m.models) or tensor_hash(a.references)!=tensor_hash(m.references):
                    raise ValueError('Actual warm trained/frozen tensors')
                if not np.array_equal(p['prediction'][:,0],d['query_x'][:,22]):raise ValueError('Old Iron changed')
            else:
                if tensor_hash(a.net)!=tensor_hash(m.net):raise ValueError('Actual independent trained tensors')
                q=d['query_x'].copy();q[:,22:]=np.nan
                if not np.array_equal(a.predict(q),p['prediction']):raise ValueError('Independent parent slots used')
            if not np.array_equal(a.predict(d['query_x']),p['prediction']):raise ValueError('Rebuilt function prediction')
            chosen=next(c for c in curves if c['step']==r['steps'])
            if metric(d['fit_y'],m.predict(d['fit_x']))!=chosen['training']:raise ValueError('Selected FIT metric')
            rebuilt=True
            summary=dict(job=r['id'],fold=r['fold'],stage=r['stage'],config=r['config']['id'],chosen_step=r['steps'],
                         curves=curves,full_FIT_trajectory_exact=True,trained_tensors_exact=True,
                         actual_optimizer_events=len(events),private_weights_and_pair_rows_not_published=True)
            if r['config']['method'] in ('pair_warm','pair_direct'):
                summary.update(pair_events_exact=True,
                    pair_RMS_mean=float(np.mean([e['mixed_raw_RMS'] for e in events])) if events else 0.,
                    partner_changed_fraction=float(np.mean([e['partner_changed_fraction'] for e in events])) if events else 0.,
                    all_categories_preserved=all(e['category_preserved_exact'] for e in events),
                    pair_lambda_mean=float(np.mean([e['lambda_mean'] for e in events])) if events else None,
                    FIT_rows_exposed=sum(e['FIT_rows'] for e in events),
                    gradient_norm_sum=sum(e.get('gradient_norm_before_clip',e.get('shared_gradient_norm',0.)) for e in events))
            summaries.append(summary)
        evidence.append(dict(id=r['id'],fold=r['fold'],stage=r['stage'],steps=r['steps'],
                             source_data_model_prediction_hashes_valid=True,saved_inference_exact=True,
                             complete_actual_FIT_training_rebuilt=rebuilt,recomputed_metrics=measured,result_sha256=sha(out/'RESULT.json')))
        print(dict(audited=r['id'],full_FIT_rebuilt=rebuilt),flush=True)
    outer=read(phase/'OUTER_REVIEW.json')
    for row in outer['rows']:
        if next(e for e in evidence if e['id']==row['job_id'])['recomputed_metrics']!=row['metrics']:
            raise ValueError('Reported outer metric')
    for fold in ('dev0','dev1','dev2'):
        inner={s['config']:s for s in summaries if s['fold']==fold and s['stage']=='inner'}
        pairs=[]
        for actual,new in [('N_continue','M_continue'),('N_field_expand','M_field_expand'),('S_direct_uniform','M_direct_uniform')]:
            prior=inner[actual];current=inner[new]
            completed_parent=prior['curves'][-1];completed=current['curves'][-1]
            prior_phase=phase.parent/('sequential_origin_v25' if actual=='S_direct_uniform' else 'function_origin_v12')
            if read(prior_phase/'results'/f'inner_{actual}_{fold}'/'CURVES.json')!=prior['curves']:
                raise ValueError('Actual same-recipe parent full curves')
            pairs.append(dict(actual=actual,new=new,ordinary_full_trajectory_exact=True,
                              matched_actual_initialization_and_update_budget=True,
                              completed_FIT_delta=completed['training']['score']-completed_parent['training']['score'],
                              completed_inner_delta=completed['selection']['score']-completed_parent['selection']['score'],
                              new_completed_FIT=completed['training']['score'],new_completed_inner=completed['selection']['score'],
                              old_completed_FIT=completed_parent['training']['score'],old_completed_inner=completed_parent['selection']['score'],
                              own_inner_chosen_steps=current['chosen_step'],pair_RMS_mean=current['pair_RMS_mean'],
                              all_categories_preserved=current['all_categories_preserved'],
                              actual_gradient_norm_sum=current['gradient_norm_sum']))
        comparisons.append(dict(fold=fold,paired=pairs,
            deltas_vs_strong={row['role']:row['delta_vs_actual_previous_winner'] for row in outer['rows'] if row['fold']==fold and row['role'].startswith(('N_','M_','S_'))}))
    replay=read(phase/'POLICY_REPLAY.json')
    policy=[dict(fold=w['fold'],static_probes=len(w['static']),learned_probes=len(w['learned']),
                 same_terminal_best=w['static'][-1]['best']==w['learned'][-1]['best']) for w in replay['worlds']]
    write(phase/'REPRESENTATIVE_CURVES_REVIEW.json',dict(all_neural_curves=summaries,paired=comparisons,
          full_FIT_reconstruction=True,original689_used=False,official_score_used=False,query_truth_not_used_for_refit=True))
    write(phase/'FEEDBACK_REVIEW.json',dict(status='complete_independent_local_review',all_checks_passed=True,
          completed_unique_jobs=len(records),inner_jobs=sum(r['stage']=='inner' for r in records),
          outer_jobs=sum(r['stage']=='outer' for r in records),failed_jobs=0,evidence=evidence,
          paired_comparisons=comparisons,winner_aggregates=outer['aggregates'],policy_replay=policy,
          complete_actual_FIT_states_audited_without_selection_or_reward_changes=True,
          scientific_promotion=False,promotion_requires_root_interpretation=True,official_score_used=False,
          new_submission_created=False,reused_development_folds=True,original689_not_exploration_reward=True,noise_floor_calibrated=False))
    write(phase/'reviewed_jobs.json',dict(reviewed=[dict(id=e['id'],result_sha256=e['result_sha256'],complete_source_bound_review=True) for e in evidence]))
    write(phase/'AUDIT_COMPLETED.json',dict(finished=datetime.now().astimezone().isoformat(),complete=True,
          no_checkpoint_selection_changed=True,seconds=time.monotonic()-started))
    print(dict(audit_complete=True,actual_unique_jobs=len(records)),flush=True)


if __name__=='__main__':
    try:audit()
    except Exception:
        import traceback
        write(phase/'AUDIT_FAILED.json',dict(traceback=traceback.format_exc()))
        raise
