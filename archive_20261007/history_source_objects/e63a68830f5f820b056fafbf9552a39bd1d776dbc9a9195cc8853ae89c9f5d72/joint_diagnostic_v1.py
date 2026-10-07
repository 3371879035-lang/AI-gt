"""One C-only invalid-evidence extraction. No guard/recipe change or selection."""
import os,sys
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import json,time
import numpy as np
import torch
from teacher_adapter import HERE,STORE,DATA,sha,read,save,resource_gate,selective_targets,stage_binding
import service_model as sm
from exact_lad import solve_lad
torch.set_num_threads(1)

def run():
    original=read(STORE/'ACTUAL_STUDENT_SOURCE_BINDING.json')
    for name,digest in original.items():
        if sha(HERE/name)!=digest:raise ValueError('original source/guard changed '+name)
    output=STORE/'JOINT_INVALID_DIAGNOSTIC.json'
    if output.exists():raise ValueError('one diagnostic evidence already exists')
    gate=resource_gate();tick=time.monotonic();last=tick
    w=stage_binding('selection');C=w['correction_calibration_idx']
    with np.load(DATA/'dataset.npz',allow_pickle=False) as z:x=z['X'].astype(float);names=z['names'].tolist()
    with np.load(DATA/'parents_w07/dev0/predictions.npz',allow_pickle=False) as z:
        a=z['selection_train_idx'].astype(int);b=z['selection_valid_idx'].astype(int)
    y=selective_targets(DATA/'dataset.npz',len(x),C)
    if not np.isnan(y[list(set(range(len(x)))-set(C))]).all():raise ValueError('C-only target scope')
    config=dict(arm='joint',fit_idx=a.tolist(),query_idx=b.tolist())
    binding,worlds=sm.load_stage_worlds(config,x[a],x[b],names)
    def callback():
        nonlocal last
        now=time.monotonic()
        if now-last>60:
            resource_gate();last=now;print(json.dumps(dict(phase='C_only_joint_diagnostic_alive',elapsed_seconds=now-tick)),flush=True)
    anchor,raw=sm.geometry(worlds,x[np.asarray(C)],True,callback)
    truth=y[np.asarray(C),1];mean=float(truth.mean())
    rms=np.sqrt(np.mean(raw*raw,axis=0));rms=np.where(rms>1e-12,rms,1.)
    phi=raw/rms
    beta,cert=solve_lad((phi/3).reshape(len(C),96),(truth-anchor.mean(1))/mean,callback,lambda_l2=.002)
    beta=beta.reshape(3,32)
    branches=anchor+mean*np.einsum('nwr,wr->nw',phi,beta)
    average=branches.mean(1)
    risk=float(abs(average-truth).sum()/truth.sum());penalty=float(.003/3*np.sum(beta*beta))
    if abs(cert['objective']-(risk+penalty))>1e-12:raise ValueError('exact literal objective drift')
    details=[]
    for branch,v in enumerate(worlds):
        v.rms=rms[branch];v.beta=beta[branch];v.mean_time=mean
        failed=None
        try:v.prediction_from(np.ones(len(C)),anchor[:,branch],raw[:,branch])
        except FloatingPointError as exc:failed=str(exc)
        details.append(dict(branch=branch,nonpositive_count=int((branches[:,branch]<=0).sum()),negative_count=int((branches[:,branch]<0).sum()),
            minimum=float(branches[:,branch].min()),maximum=float(branches[:,branch].max()),finite=bool(np.isfinite(branches[:,branch]).all()),
            beta_l2=float(np.linalg.norm(beta[branch])),original_guard_error=failed))
    report=dict(status='C_ONLY_UNCONSTRAINED_JOINT_INVALID_BRANCH_DIAGNOSTIC_NOT_CANDIDATE',source_files=original,diagnostic_sha256=sha(__file__),
        stage='selection',fold='dev0',C_rows=len(C),target_rows_decoded=C,innerB_targets_read=False,outer_targets_read=False,innerB_scored=False,outer_scored=False,
        fixed_rank_per_branch=32,fixed_joint_lambda_l2=.002,mean_Time=mean,rms=rms.tolist(),beta=beta.tolist(),solver_certificate=cert,
        finalmean_C_WMAPE=risk,zero_C_WMAPE=float(abs(anchor.mean(1)-truth).sum()/truth.sum()),literal_penalty=penalty,exact_objective=risk+penalty,
        branches=details,finalmean_nonpositive_count=int((average<=0).sum()),finalmean_negative_count=int((average<0).sum()),finalmean_minimum=float(average.min()),finalmean_maximum=float(average.max()),
        finalmean_finite=bool(np.isfinite(average).all()),original_allbranch_guard_preserved=True,new_teacher_fits=False,recipe_changed=False,
        inner_or_outer_benefit_established=False,actual_resource_gate=gate,seconds=time.monotonic()-tick)
    save(output,report)
    print(json.dumps({k:report[k] for k in ('status','finalmean_C_WMAPE','literal_penalty','finalmean_nonpositive_count','finalmean_minimum','seconds')}),flush=True)

if __name__=='__main__':run()
