"""Run one finite research island against shared, verified G0 parent artifacts."""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
from pathlib import Path
import argparse,json,sys,time,traceback,importlib.metadata
import numpy as np
from contracts import read,write,sha,load_pack,load_data,metric,compose,guard,check_time
from taskspace import fit_stage,predict
from t2 import fit_weights,anchor
HERE=Path(__file__).resolve().parent
ARMS={
 'pc':[('prior',False,False,0),('quadratic_pc',False,False,5),('robust_pc',False,True,5)],
 'attention':[('quadratic_apc',True,False,5),('robust_apc',True,True,5)]}

def source_identity():return {p.name:sha(p) for p in HERE.glob('*.py')}

def run_neural(artifact,fold,island,stage,output,repo):
    pack,components,manifest=load_pack(artifact,fold);x,y,groups,names=load_data(repo,manifest)
    tr,va,it,st=[pack[k] for k in ('train','valid','inner_train','inner_stop')]
    seeds=[2026093001,2026093002] if stage=='screen' else [2026093003,2026093004]
    records=[];bm=metric(y[va],pack['parent_valid'])
    for name,att,rob,steps in ARMS[island]:
        predictions=[];workers=[]
        for seed in seeds:
            guard();start=time.monotonic();config=dict(attention=att,robust=rob,steps=steps)
            net,inner=fit_stage(x[it],y[it,1],pack['parent_inner_train'][:,1],groups,config,seed,stop=(x[st],y[st,1],pack['parent_inner_stop'][:,1]))
            net,refit=fit_stage(x[tr],y[tr,1],pack['parent_train'][:,1],groups,config,seed,epochs=inner['selected_epochs'])
            vx=np.clip((x[va]-refit['center'])/refit['scale'],-8,8).astype(np.float32)
            p,aux=predict(net,vx,pack['parent_valid'][:,1],steps);z,zero=predict(net,vx,pack['parent_valid'][:,1],0)
            pred=compose(pack['parent_valid'],p);zm=metric(y[va],compose(pack['parent_valid'],z));cm=metric(y[va],pred)
            folder=output/(name+'_'+str(seed));folder.mkdir(parents=True,exist_ok=True)
            import torch
            torch.save(dict(state=net.state_dict(),config=config,features=names,groups=groups,center=refit['center'].tolist(),scale=refit['scale'].tolist()),folder/'model.pt')
            np.savez_compressed(folder/'predictions.npz',valid=va,y=y[va],parent=pack['parent_valid'],pred=pred,zero_step=z,energy=aux['energy'],weights=aux['weights'],proposals=aux['proposals'])
            record=dict(id=name,seed=seed,config=config,selected_epochs=inner['selected_epochs'],inner_curve=inner['curve'],refit_curve=refit['curve'],best_trained_diagnostic=inner['best_trained_diagnostic'],metrics=cm,delta=cm['score']-bm['score'],iterative_delta=cm['score']-zm['score'],energy_before=float(aux['energy'][:,0].mean()),energy_after=float(aux['energy'][:,-1].mean()),precision_mean=aux['weights'].mean(0).tolist(),parameters=refit['parameters'],seconds=time.monotonic()-start,prediction_sha256=sha(folder/'predictions.npz'),model_sha256=sha(folder/'model.pt'))
            if aux['closed_form'] is not None:
                closed=pack['parent_valid'][:,1]*np.exp(aux['closed_form'].astype(float))
                record['closed_form_metrics']=metric(y[va],compose(pack['parent_valid'],closed))
                record['closed_form_scope']='Quadratic task PC is weighted proposal fusion; not evidence of a uniquely iterative advantage'
            write(folder/'RESULT.json',record);workers.append(record);predictions.append(p)
            print(json.dumps(dict(fold=fold,id=name,seed=seed,delta=record['delta'],epoch=record['selected_epochs'])),flush=True)
        pred=compose(pack['parent_valid'],np.mean(predictions,axis=0));cm=metric(y[va],pred)
        np.savez_compressed(output/(name+'_ensemble.npz'),y=y[va],valid=va,parent=pack['parent_valid'],pred=pred)
        records.append(dict(id=name,metrics=cm,parent_metrics=bm,delta=cm['score']-bm['score'],seeds=seeds,workers=workers,ensemble_prediction_sha256=sha(output/(name+'_ensemble.npz'))))
    return records,dict(parent_context=manifest['key'],parent_scope='frozen G0 six-seed research proxy, not the official T2 deployment vector',test_rows_used=False)

def run_t2(artifact,fold,output,repo):
    pack,c,m=load_pack(artifact,fold);x,y,groups,names=load_data(repo,m)
    tr,va,it,st=[pack[k] for k in ('train','valid','inner_train','inner_stop')];bm=metric(y[va],pack['parent_valid']);records=[]
    # These are training-side diagnostics, not selection from outer folds.
    err=c['train'][:,1:]-y[tr,1,None]
    corr=np.corrcoef(err,rowvar=False)
    diagnostics=dict(expert_residual_correlation=corr.tolist(),equal_weight_oof_mae=float(np.abs(y[tr,1]-c['train'][:,1:].mean(1)).mean()),prefix_sizes={},leave_one_out={},scope='honest OOF within outer training only; no chosen seed subset')
    for k in (2,4,6):
        p=.5*c['train'][:,0]+.5*c['train'][:,1:1+k].mean(1)
        diagnostics['prefix_sizes'][str(k)]=float(np.abs(y[tr,1]-p).sum()/np.abs(y[tr,1]).sum())
    for k in range(6):
        p=.5*c['train'][:,0]+.5*np.delete(c['train'][:,1:],k,axis=1).mean(1)
        diagnostics['leave_one_out'][str(k)]=float(np.abs(y[tr,1]-p).sum()/np.abs(y[tr,1]).sum())
    for mode in ('blend','seven'):
        guard();w0,inner=fit_weights(c['inner_train'],y[it,1],mode=mode)
        si=float(np.abs(y[st,1]-c['inner_stop']@w0).sum()/np.abs(y[st,1]).sum())
        sb=float(np.abs(y[st,1]-pack['parent_inner_stop'][:,1]).sum()/np.abs(y[st,1]).sum())
        use=si<sb-1e-7
        wf,full=fit_weights(c['train'],y[tr,1],mode=mode)
        final=c['valid']@wf if use else pack['parent_valid'][:,1].copy()
        pred=compose(pack['parent_valid'],final);cm=metric(y[va],pred)
        diagnostic=metric(y[va],compose(pack['parent_valid'],c['valid']@wf))
        np.savez_compressed(output/(mode+'_ensemble.npz'),valid=va,y=y[va],parent=pack['parent_valid'],pred=pred,weights=wf if use else anchor())
        records.append(dict(id=mode,metrics=cm,parent_metrics=bm,delta=cm['score']-bm['score'],selected_by_inner_stop=use,inner_stop_candidate_wmape=si,inner_stop_parent_wmape=sb,inner_fit=inner,full_oof_fit=full,ungated_diagnostic_only=diagnostic,scope='learned OOF aggregation, not fresh Product expert training',ensemble_prediction_sha256=sha(output/(mode+'_ensemble.npz'))))
    return records,dict(parent_context=m['key'],diagnostics=diagnostics,source_expert_seeds=m['identity']['seeds'],test_rows_used=False)

def main():
    p=argparse.ArgumentParser();p.add_argument('--island',choices=['pc','attention','t2'],required=True);p.add_argument('--fold',choices=['dev0','dev1'],required=True)
    p.add_argument('--stage',choices=['screen','confirm'],default='screen');p.add_argument('--artifact',type=Path,required=True);p.add_argument('--repo',type=Path,default=HERE.parents[1]);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    start=time.monotonic();a.output.mkdir(parents=True,exist_ok=True);sources=source_identity()
    result=dict(status='failed',stage=a.stage,island=a.island,fold=a.fold,source_sha256=sources,official_score=None,submission_zip_created=False)
    try:
        if not check_time(new=True):raise TimeoutError('No new task after 18:00 Shanghai')
        if a.island=='t2' and a.stage!='screen':raise ValueError('Do not repeat deterministic T2 fit as new evidence')
        if a.island=='t2':records,meta=run_t2(a.artifact,a.fold,a.output,a.repo)
        else:records,meta=run_neural(a.artifact,a.fold,a.island,a.stage,a.output,a.repo)
        if source_identity()!=sources:raise ValueError('Executing source drift')
        result.update(status='completed',records=records,metadata=meta)
    except Exception:result['error']=traceback.format_exc()
    result['seconds']=time.monotonic()-start;result['environment']={k:importlib.metadata.version(k) for k in ('numpy','scipy','scikit-learn','torch')}
    write(a.output/'REPORT.json',result)
    print(json.dumps({k:result[k] for k in ('status','seconds','island','fold')}),flush=True)
    if result['status']!='completed':print(result['error'],file=sys.stderr);return 1
    return 0
if __name__=='__main__':sys.exit(main())
