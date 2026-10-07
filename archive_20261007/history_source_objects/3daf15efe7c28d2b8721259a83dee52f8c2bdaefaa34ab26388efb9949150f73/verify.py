"""Freeze paired inner decisions, then check matched reused local outer folds."""
import argparse,os,shutil,traceback
from pathlib import Path
from datetime import datetime
import numpy as np
from common import ROOT,read,write,sha
from resource_runner import batch,identity,alive
from paired_model import DEFAULT,critic
from verification_worker import load_blind

SEARCH=ROOT.parent/'expert_origin_v3'
PREVIOUS=ROOT.parent/'verification_v1'
COHERENT=[('Product_consistency',dict(DEFAULT,input='teacher_level',supervision='paired_consistency')),
          ('Product_paired_mean',dict(DEFAULT,input='teacher_level',supervision='paired_mean')),
          ('Product_teacher_level_independent',dict(DEFAULT,input='teacher_level')),
          ('Attention_finite_consistency',dict(DEFAULT,family='attention',input='teacher_level',head='finite_size',supervision='paired_consistency',pc=False))]

def prepare():
    from prepare_hierarchical import prepare as frozen_prepare
    frozen_prepare()

def read_prediction(path,expected_hash,expected_ids):
    if sha(path)!=expected_hash:raise ValueError('Prediction record changed')
    with np.load(path,allow_pickle=False) as z:
        if not np.array_equal(z['query_ids'],expected_ids):raise ValueError('Matched prediction row order changed')
        return z['prediction'].copy()

def metrics(s,jobs):
    rows=[]
    for f in s['folds']:
        fold=f['fold']
        with np.load(f['data'],allow_pickle=False) as z:qids=z['query_ids'].copy();qp=z['query_parent'].copy()
        refs={name:read_prediction(r['prediction'],r['sha256'],qids) for name,r in f['references'].items()}
        controljob=next(j for j in jobs if j['fold']==fold and j['role']=='multi_fit_control');out=Path(controljob['out']);cr=read(out/'RESULT.json')
        control=read_prediction(out/'prediction.npz',cr['prediction_sha256'],qids)
        drift=float(np.max(np.abs(control-refs['multi_fit_control'])))
        if not np.array_equal(control,refs['multi_fit_control']):raise ValueError('Actual matched multi-fit history not reproduced exactly: '+str(drift))
        control_drifts={'multi_fit_control':drift}
        for role,name in [('paired_mean_control','Product_paired_mean'),('previous_expert_control','previous_expert'),('previous_measurement_control','previous_measurement'),('previous_drift_control','previous_drift'),('previous_pair_control','previous_pair'),('previous_domain_control','previous_domain'),('previous_posterior_control','previous_posterior')]:
            cj=next(j for j in jobs if j['fold']==fold and j['role']==role);co=Path(cj['out']);rr=read(co/'RESULT.json')
            cp=read_prediction(co/'prediction.npz',rr['prediction_sha256'],qids)
            control_drifts[role]=float(np.max(np.abs(cp-refs[name])))
            if not np.array_equal(cp,refs[name]):raise ValueError('Matched history control changed: '+role)

        if sha(f['original_final'])!=f['original_final_sha256']:raise ValueError('Matched target/baseline source changed')
        # Metrics process only: all jobs finished and immutable choices verified.
        with np.load(f['original_final'],allow_pickle=False) as z:y,va,parent=z['y'].copy(),z['valid_idx'].copy(),z['parent'].copy()
        if not np.array_equal(qp,parent[:,1]):raise ValueError('Different T2 local parent')
        truth=y[va,1];den=np.abs(truth).sum();baseline_error=np.abs(truth-qp);ref_errors={n:np.abs(truth-p) for n,p in refs.items()}
        for j in (j for j in jobs if j['fold']==fold):
            out=Path(j['out']);r=read(out/'RESULT.json');pred=read_prediction(out/'prediction.npz',r['prediction_sha256'],qids);err=np.abs(truth-pred)
            row={'fold':fold,'role':j['role'],'graph':j['graph'],'steps':j['steps'],'mix':j['mix'],
                'wmape_time':float(err.sum()/den),'delta_total_vs_matched_T2':float(50*(baseline_error-err).sum()/den),
                'multi_fit_control_exact_drift':drift,'historical_control_exact_drifts':control_drifts,'exact_model_replay':r['exact_model_replay'],'inner_only_epoch_mix_selection':True}
            row.update({'delta_total_vs_matched_'+name:float(50*(values-err).sum()/den) for name,values in ref_errors.items()})
            rows.append(row)
    means={role:{key:float(np.mean([r[key] for r in rows if r['role']==role])) for key in rows[0] if key.startswith('delta_total_vs_')} for role in {r['role'] for r in rows}}
    write(ROOT/'REPORT.json',{'status':'HIERARCHICAL_POSTERIOR_FROZEN_MATCHED_OUTER_COMPLETED','results':rows,'mean_deltas':means,
        'local_only':True,'reused_development_outer':True,'confirmation_not_opened':True,'official_reward_used':False,
        'noise_floor_not_calibrated':True,'submission_created':False,'deployment_parent_changed':False})

def run():
    fd=os.open(ROOT/'DRIVER.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    write(ROOT/'DRIVER.json',{'identity':identity(os.getpid()),'started_at':datetime.now().astimezone().isoformat()})
    try:
        s=read(ROOT/'SESSION.json')
        for n,h in s['sources'].items():
            if sha(ROOT/n)!=h or sha(ROOT/'snapshots/frozen'/n)!=h:raise ValueError('Frozen source changed')
        if sha(ROOT/'FROZEN_CHOICES.json')!=s['frozen_choices_sha256'] or sha(ROOT/'FROZEN_JOBS.json')!=s['frozen_jobs_sha256']:raise ValueError('Frozen decisions changed')
        jobs=read(ROOT/'FROZEN_JOBS.json');write(ROOT/'PHASE.json',{'phase':'hierarchical_posterior_label_blind_frozen_refits','jobs':len(jobs)});evidence=batch(jobs)
        if any(not (Path(j['out'])/'RESULT.json').exists() for j in jobs):raise RuntimeError('Incomplete frozen verification')
        metrics(s,jobs);write(ROOT/'BATCH_RUNTIME.json',evidence);write(ROOT/'PHASE.json',{'phase':'hierarchical_posterior_verification_complete_requires_supervisor'})
        print('Expert frozen verification complete, results remain reused local development evidence',flush=True)
    except Exception:
        write(ROOT/'FAILED.json',{'traceback':traceback.format_exc()});raise
    finally:(ROOT/'DRIVER.lock').unlink(missing_ok=True)

def snapshot():
    d=read(ROOT/'DRIVER.json') if (ROOT/'DRIVER.json').exists() else None
    result={'time':datetime.now().astimezone().isoformat(),'driver':d,'driver_alive':bool(d and alive(d['identity'])),
        'phase':read(ROOT/'PHASE.json') if (ROOT/'PHASE.json').exists() else None,
        'live':read(ROOT/'LIVE.json') if (ROOT/'LIVE.json').exists() else None,
        'completed':len(list((ROOT/'results').glob('*/RESULT.json'))),
        'failures':[str(p) for p in (ROOT/'results').glob('*/FAILED.json')],
        'driver_failure':read(ROOT/'FAILED.json') if (ROOT/'FAILED.json').exists() else None,
        'report':read(ROOT/'REPORT.json') if (ROOT/'REPORT.json').exists() else None}
    print(__import__('json').dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run','snapshot']);a=p.parse_args();{'prepare':prepare,'run':run,'snapshot':snapshot}[a.mode]()
