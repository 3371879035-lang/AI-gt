"""All saved artifacts; nine predetermined full trajectories and actual role pairing."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import sys,pickle,copy,time,traceback
import numpy as np
from datetime import datetime
from common import ROOT,read,write,sha,metric
phase=ROOT/'role_origin_v36'
sys.path.insert(0,str(phase/'snapshot'))
from router import create
from role_model import roles,estimate
from whole_model import state_hash,Preprocessor

REPRESENTATIVES=('R_time_self_estimate','R_time_disjoint_estimate','R_direct_disjoint_estimate')

def audit():
    if not (phase/'REPORT.json').exists() or not read(phase/'PRE_METRIC_GATE.json')['passed']:
        raise ValueError('No waiting: completed blind artifact/control gate required')
    if (phase/'AUDIT_COMPLETED.json').exists():
        raise RuntimeError('Completed audit cannot be repeated')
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
        if set(d['fit_ids'])&set(d['query_ids']) or not np.array_equal(d['query_ids'],p['query_ids']):
            raise ValueError('FIT/query identities')
        m=pickle.loads((out/'model.pkl').read_bytes())
        if not np.array_equal(m.predict(d['query_x']),p['prediction']):raise ValueError('Saved inference')
        if r['stage']=='outer':
            if set(d)!={'fit_x','fit_y','fit_ids','query_x','query_ids'}:raise ValueError('Outer truth present')
            mp=ROOT.parent/'aggressive_origin_20261002/joint_kernel_v5/metrics_only'/f"{r['fold']}.npz"
            if sha(mp)!=session['metrics_only_sha256'][r['fold']]:raise ValueError('Metric source changed')
            t=dict(np.load(mp,allow_pickle=False))
            if not np.array_equal(t['ids'],p['query_ids']):raise ValueError('Metric IDs')
            measured=metric(t['y'],p['prediction'])
        else:
            measured=metric(d['selection_y'],p['prediction'])
            if measured!=r['metrics']:raise ValueError('Inner metric')
        rebuilt=False;cs=read(out/'CURVES.json')
        if r['config']['method']=='role_adaptation':
            if sha(out/'STAGES.json')!=r['stage_events_sha256']:raise ValueError('Source events changed')
            ev=read(out/'STAGES.json');a,e=roles(d['fit_ids'],job['seed'])
            if not np.array_equal(m.fit_ids,d['fit_ids']) or not np.array_equal(m.query_ids,d['query_ids']):
                raise ValueError('Saved role identities')
            if any(not np.array_equal(ids,d['fit_ids'][ix]) for ids,ix in zip(m.role_ids,(a,e))):
                raise ValueError('Canonical label-blind role map')
            if set(m.role_ids[0])&set(m.role_ids[1]) or abs(len(a)-len(e))>1:
                raise ValueError('Role disjointness/budget')
            origin=r['config']['origin'];pc=r['config']['mechanism'].endswith('_pc')
            self_mode=r['config']['mechanism']=='self_estimate'
            selected=next(z for z in cs if z['step']==m.steps)
            if m.steps!=r['steps']:raise ValueError('Frozen own-inner step')
            for branch,(ix,jx) in enumerate(((a,e),(e,a))):
                rep=m.representations[branch]
                if rep['pre'].digest()!=Preprocessor().fit(d['fit_x'][ix]).digest():
                    raise ValueError('Source normalization contains other role')
                if not np.array_equal(rep['unit'],d['fit_y'][ix].mean(0)):
                    raise ValueError('Source units contain other role')
                if state_hash(rep['net'].state_dict())!=selected['representation_state_hashes'][branch]:
                    raise ValueError('Selected source tensors')
                estimate_ix=ix if self_mode else jx
                check=estimate(copy.deepcopy(rep),d['fit_x'][estimate_ix],d['fit_y'][estimate_ix],origin,pc)
                if not np.array_equal(check['coefficients'].numpy(),rep['coefficients'].numpy()):
                    raise ValueError('Frozen role-estimation coefficients')
            if origin=='direct':
                q=d['query_x'].copy();q[:,22:]=np.nan
                if not np.array_equal(m.predict(q),p['prediction']):raise ValueError('Direct parent leakage')
            elif origin=='time' and not np.array_equal(p['prediction'][:,0],d['query_x'][:,22]):
                raise ValueError('Old Iron changed')
            if r['stage']=='inner' and r['config']['id'] in REPRESENTATIVES:
                fresh=create(job['config']);fresh.bind_ids(d['fit_ids'],d['query_ids'])
                h=fresh.fit(d['fit_x'],d['fit_y'],selection=(d['query_x'],d['selection_y']),
                    fixed=job['fixed_steps'],seed=job['seed'])
                if h['curves']!=cs or h['stage_events']!=ev or h['steps']!=r['steps']:
                    raise ValueError('Representative full source trajectory mismatch')
                if not np.array_equal(fresh.predict(d['query_x']),p['prediction']):
                    raise ValueError('Representative full inference')
                for one,two in zip(fresh.representations,m.representations):
                    if state_hash(one['net'].state_dict())!=state_hash(two['net'].state_dict()) or not np.array_equal(one['coefficients'].numpy(),two['coefficients'].numpy()):
                        raise ValueError('Representative final tensors/head')
                rebuilt=True
            summaries.append(dict(job=r['id'],config=r['config']['id'],stage=r['stage'],fold=r['fold'],
                selected=r['steps'],curves=cs,actual_source_updates=len(ev),
                actual_source_row_exposures=sum(z['rows'] for z in ev),
                source_gradient_sum=sum(z['gradient_norm'] for z in ev),
                complete_trajectory_rebuilt=rebuilt,role_ids_checked=True,
                upstream_T2_not_end_to_end_label_role_honest=True))
        evidence.append(dict(id=r['id'],source_data_model_prediction_hashes_valid=True,
            saved_inference_exact=True,full_trajectory_rebuilt=rebuilt,recomputed_metrics=measured,
            result_sha256=sha(out/'RESULT.json')))
        print(dict(audited=r['id'],representative_full_rebuild=rebuilt),flush=True)
    paired=[]
    # All nine production self/disjoint pairs, not only the short engineering check.
    for fold in ('dev0','dev1','dev2'):
        for origin in ('time','dual','direct'):
            one=phase/'results'/f'inner_R_{origin}_self_estimate_{fold}'
            two=phase/'results'/f'inner_R_{origin}_disjoint_estimate_{fold}'
            if sha(one/'STAGES.json')!=sha(two/'STAGES.json'):
                raise ValueError('Paired source optimization changed with head label role')
            c1,c2=read(one/'CURVES.json'),read(two/'CURVES.json')
            if [(z['step'],z['representation_state_hashes']) for z in c1]!=[(z['step'],z['representation_state_hashes']) for z in c2]:
                raise ValueError('Paired source checkpoint tensors differ')
            paired.append(dict(fold=fold,origin=origin,actual_source_full_events_and_checkpoint_tensors_exact=True,
                self_estimation_job=one.name,disjoint_estimation_job=two.name,
                completed_FIT_delta=c2[-1]['training']['score']-c1[-1]['training']['score'],
                completed_inner_delta=c2[-1]['selection']['score']-c1[-1]['selection']['score']))
    if sum(e['full_trajectory_rebuilt'] for e in evidence)!=9:raise ValueError('Representative count')
    outer=read(phase/'OUTER_REVIEW.json')
    for row in outer['rows']:
        if next(e for e in evidence if e['id']==row['job_id'])['recomputed_metrics']!=row['metrics']:
            raise ValueError('Outer metric recomputation')
    write(phase/'REPRESENTATIVE_CURVES_REVIEW.json',dict(all_new_curves=summaries,
        all_actual_self_disjoint_pairs=paired,all_saved_artifacts_audited=True,
        representative_full_trajectory_count=9,all_trajectories_rebuilt=False))
    write(phase/'FEEDBACK_REVIEW.json',dict(status='artifact_audit_complete_pending_root_interpretation',
        all_checks_passed=True,completed_unique_jobs=len(results),evidence=evidence,
        representative_full_trajectory_count=9,all_trajectories_rebuilt=False,
        actual_self_disjoint_pairs=paired,winner_aggregates=outer['aggregates'],
        scientific_promotion=False,reused_development_folds=True))
    write(phase/'reviewed_jobs.json',dict(reviewed=[dict(id=e['id'],result_sha256=e['result_sha256'],
        artifact_and_saved_inference_review=True,full_trajectory_rebuilt=e['full_trajectory_rebuilt']) for e in evidence]))
    write(phase/'AUDIT_COMPLETED.json',dict(complete=True,finished=datetime.now().astimezone().isoformat(),
        seconds=time.monotonic()-started,representative_full_trajectory_count=9,
        full_all_trajectory_rebuild_claimed=False,all_nine_source_pairs_exact=True))

if __name__=='__main__':
    try:audit()
    except Exception:
        write(phase/'AUDIT_FAILED.json',dict(traceback=traceback.format_exc()));raise
