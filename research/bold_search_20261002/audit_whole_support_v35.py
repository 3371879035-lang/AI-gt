"""Audit all artifacts and reconstruct a preregistered representative subset, not every fit."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import sys,pickle,time,traceback
import numpy as np
import torch
from datetime import datetime
from common import ROOT,read,write,sha,metric
phase=ROOT/'whole_support_origin_v35';sys.path.insert(0,str(phase/'snapshot'))
from router import create
from whole_model import state_hash

def audit():
    if not (phase/'REPORT.json').exists() or not read(phase/'PRE_METRIC_GATE.json')['passed']:
        raise ValueError('No waiting; all blind artifacts and exact controls must pass first')
    if (phase/'AUDIT_COMPLETED.json').exists():raise RuntimeError('Completed audit not repeated')
    session=read(phase/'SESSION.json');started=time.monotonic();evidence=[];summaries=[]
    for name,digest in session['sources'].items():
        if sha(phase/'snapshot'/name)!=digest:raise ValueError('Frozen source changed')
    results=[read(p) for p in sorted((phase/'results').glob('*/RESULT.json'))]
    if len(results)!=len(list((phase/'jobs').glob('*.json'))):raise ValueError('Missing jobs')
    for r in results:
        out=phase/'results'/r['id'];job=read(phase/'jobs'/(r['id']+'.json'))
        if r['sources']!=session['sources'] or r['config']!=job['config'] or r['data_sha256']!=sha(job['data']):
            raise ValueError('Source/data/recipe mismatch')
        for name,key in [('model.pkl','model_sha256'),('prediction.npz','prediction_sha256'),('CURVES.json','curves_sha256')]:
            if sha(out/name)!=r[key]:raise ValueError('Artifact changed')
        d=dict(np.load(job['data'],allow_pickle=False));p=dict(np.load(out/'prediction.npz',allow_pickle=False))
        if set(d['fit_ids'])&set(d['query_ids']) or not np.array_equal(p['query_ids'],d['query_ids']):
            raise ValueError('Actual roles changed')
        m=pickle.loads((out/'model.pkl').read_bytes())
        if not np.array_equal(m.predict(d['query_x']),p['prediction']):raise ValueError('Saved inference')
        if r['stage']=='outer':
            if set(d)!={'fit_x','fit_y','fit_ids','query_x','query_ids'}:raise ValueError('Outer input has truth')
            mp=ROOT.parent/'aggressive_origin_20261002/joint_kernel_v5/metrics_only'/f"{r['fold']}.npz"
            if sha(mp)!=session['metrics_only_sha256'][r['fold']]:raise ValueError('Metric source changed')
            truth=dict(np.load(mp,allow_pickle=False))
            if not np.array_equal(truth['ids'],p['query_ids']):raise ValueError('Metric IDs')
            measured=metric(truth['y'],p['prediction'])
        else:
            measured=metric(d['selection_y'],p['prediction'])
            if measured!=r['metrics']:raise ValueError('Inner metric')
        rebuilt=False;curves=read(out/'CURVES.json')
        if r['config']['method']=='whole_support':
            if sha(out/'STAGES.json')!=r['stage_events_sha256']:raise ValueError('Events changed')
            events=read(out/'STAGES.json')
            if not np.array_equal(np.sort(d['fit_ids']),m.memory_ids) or m.pre.digest()!=curves[0]['preprocessing_sha256']:
                raise ValueError('Whole FIT identity or normalization')
            if r['config']['origin']=='direct':
                blind=d['query_x'].copy();blind[:,22:]=np.nan
                if not np.array_equal(m.predict(blind),p['prediction']):raise ValueError('Direct parent leakage')
            elif r['config']['origin']=='time' and not np.array_equal(p['prediction'][:,0],d['query_x'][:,22]):
                raise ValueError('Old Iron')
            if r['steps']!=m.steps:raise ValueError('Frozen step')
            if r['steps']!=0 or r['config']['origin']=='direct':
                selected=next(c for c in curves if c['step']==m.steps)
                # Hash binds exact selected representation tensors, not every intermediate tensor.
                if state_hash(m.net.state_dict())!=selected['parameter_sha256']:raise ValueError('Selected state')
            # Nine predeclared trajectories (3 modes x 3 folds); not selected after outer.
            if r['stage']=='inner' and r['config']['id'] in ('W_time_fit_risk','W_time_deleted_risk','W_dual_deleted_risk'):
                a=create(job['config']);a.bind_ids(d['fit_ids'],d['query_ids'])
                h=a.fit(d['fit_x'],d['fit_y'],selection=(d['query_x'],d['selection_y']),
                        fixed=job['fixed_steps'],seed=job['seed'])
                if h['curves']!=curves or h['stage_events']!=events or h['steps']!=r['steps']:
                    raise ValueError('Representative full trajectory mismatch')
                if state_hash(a.net.state_dict())!=state_hash(m.net.state_dict()) or not np.array_equal(a.coefficients.numpy(),m.coefficients.numpy()):
                    raise ValueError('Representative final tensors/coefficients')
                if not np.array_equal(a.predict(d['query_x']),p['prediction']):raise ValueError('Rebuilt inference')
                rebuilt=True
            summaries.append(dict(job=r['id'],config=r['config']['id'],fold=r['fold'],stage=r['stage'],
                steps=r['steps'],curves=curves,updates=len(events),
                attention_gradient_sum=sum(e['attention_gradient_norm'] for e in events),
                actual_FIT_row_exposures=sum(e['rows'] for e in events),
                max_leverage=max(e['leverage_max'] for e in events) if events else 0.,
                complete_trajectory_rebuilt=rebuilt))
        evidence.append(dict(id=r['id'],source_data_model_prediction_hashes_valid=True,saved_inference_exact=True,
            full_trajectory_rebuilt=rebuilt,recomputed_metrics=measured,result_sha256=sha(out/'RESULT.json')))
        print(dict(audited=r['id'],representative_full_rebuild=rebuilt),flush=True)
    if sum(e['full_trajectory_rebuilt'] for e in evidence)!=9:raise ValueError('Representative audit incomplete')
    outer=read(phase/'OUTER_REVIEW.json')
    for row in outer['rows']:
        if next(e for e in evidence if e['id']==row['job_id'])['recomputed_metrics']!=row['metrics']:
            raise ValueError('Outer metric recomputation')
    write(phase/'REPRESENTATIVE_CURVES_REVIEW.json',dict(all_new_curves=summaries,
        representative_full_trajectory_count=9,all_saved_artifacts_audited=True,
        all_trajectories_rebuilt=False,preregistered_representatives=True))
    write(phase/'FEEDBACK_REVIEW.json',dict(status='artifact_audit_complete_pending_root_interpretation',
        all_checks_passed=True,completed_unique_jobs=len(results),evidence=evidence,
        representative_full_trajectory_count=9,all_trajectories_rebuilt=False,
        winner_aggregates=outer['aggregates'],scientific_promotion=False,reused_development_folds=True))
    write(phase/'reviewed_jobs.json',dict(reviewed=[dict(id=e['id'],result_sha256=e['result_sha256'],
        artifact_and_saved_inference_review=True,full_trajectory_rebuilt=e['full_trajectory_rebuilt']) for e in evidence]))
    write(phase/'AUDIT_COMPLETED.json',dict(complete=True,finished=datetime.now().astimezone().isoformat(),
        seconds=time.monotonic()-started,representative_full_trajectory_count=9,
        full_all_trajectory_rebuild_claimed=False))

if __name__=='__main__':
    try:audit()
    except Exception:
        write(phase/'AUDIT_FAILED.json',dict(traceback=traceback.format_exc()));raise
