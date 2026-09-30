"""Three parallel post-r00 research islands.
- seed8: fixed 6->8 ProductTime variance probe
- r09: matched six-seed frozen residual-transfer test
- common: seventh expert trained on the six-expert common residual
All use the same frozen G0 parent packs and never read competition test labels.
"""
from __future__ import annotations
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import argparse, importlib.util, json, sys, time, traceback
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
sys.path.insert(0,str(HERE))
from contracts import load_pack,load_data,metric,compose,guard,check_time,write,sha
import afternoon

NEW_SEEDS=(260935,260936)
BETA_GRID=(0.0,0.25,0.5,1.0)

def load_module(name,path):
    s=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

def seven_expert_time(mdv2,experts,specialist):
    mdv2=np.asarray(mdv2,float);experts=np.asarray(experts,float);specialist=np.asarray(specialist,float)
    if experts.ndim!=2 or experts.shape[1]!=6 or mdv2.shape!=(len(experts),) or specialist.shape!=(len(experts),):
        raise ValueError('seven-expert shape')
    # beta=0 specialist can equal the old six-expert mean; then this is exactly old T2.
    return .5*mdv2+.5*np.column_stack([experts,specialist]).mean(1)

def choose_beta(y,parent,delta,grid=BETA_GRID):
    y=np.asarray(y,float);parent=np.asarray(parent,float);delta=np.asarray(delta,float)
    best=(None,float('inf'))
    for b in grid:
        pred=parent+float(b)*delta
        s=float(np.abs(y-pred).sum()/np.abs(y).sum())
        if s<best[1]-1e-15:best=(float(b),s)
    return best

def product_recipe():
    import json
    m=json.loads((REPO/'work/structural_dream_20260927_r03_submission/MANIFEST.json').read_text(encoding='utf-8'))
    return m['recipe']

def run_seed8(pack,c,x,y,names,fold,output):
    tr,va=pack['train'],pack['valid']
    dist=load_module('_pcday_distribution',REPO/'work/structural_dream_20260927_r03_confirm/distribution.py')
    recipe=product_recipe();new=[];meta=[]
    with threadpool_limits(limits=1):
        for seed in NEW_SEEDS:
            guard();p,m=dist.fit_predict(recipe,x[tr],y[tr],x[va],seed=seed,feature_names=names)
            new.append(p[:,1]);meta.append(dict(seed=seed,selected_epochs=m.get('selected_epochs')))
    old=c['valid'][:,1:]
    time8=.5*c['valid'][:,0]+.5*np.column_stack([old,*new]).mean(1)
    pred=compose(pack['parent_valid'],time8)
    bm=metric(y[va],pack['parent_valid']);cm=metric(y[va],pred)
    np.savez_compressed(output/'seed8_predictions.npz',valid=va,parent=pack['parent_valid'],pred=pred,new=np.column_stack(new))
    return dict(id='seed8',parent_metrics=bm,metrics=cm,delta=cm['score']-bm['score'],new_seeds=list(NEW_SEEDS),metadata=meta,
                prediction_sha256=sha(output/'seed8_predictions.npz'),
                interpretation='Fixed predeclared 6->8 bagging probe; not a structural innovation and no seed selection.')

def r09_recipe():
    data=json.loads((REPO/'work/structural_dream_20260927_r09_verify/CANDIDATES.json').read_text(encoding='utf-8'))
    for row in data:
        if row.get('recipe',{}).get('verification_mode')=='fixed_transfer':
            return row['recipe']
    raise RuntimeError('R09 fixed-transfer recipe not found')

def run_r09(pack,c,x,y,names,fold,output,seeds):
    tr,va=pack['train'],pack['valid']
    mod=load_module('_pcday_r09',REPO/'work/structural_dream_20260927_r09_verify/neural.py')
    recipe=r09_recipe();cols=[];meta=[]
    with threadpool_limits(limits=1):
        for seed in seeds:
            guard();p,m=mod.fit_predict(recipe,x[tr],y[tr],x[va],seed=int(seed),feature_names=names)
            cols.append(p[:,1]);meta.append(dict(seed=int(seed),correction_mae=m.get('correction_mae')))
    time=.5*c['valid'][:,0]+.5*np.mean(np.column_stack(cols),axis=1)
    pred=compose(pack['parent_valid'],time)
    bm=metric(y[va],pack['parent_valid']);cm=metric(y[va],pred)
    np.savez_compressed(output/'r09_predictions.npz',valid=va,parent=pack['parent_valid'],pred=pred,corrected=np.column_stack(cols))
    return dict(id='r09_to_t2',parent_metrics=bm,metrics=cm,delta=cm['score']-bm['score'],seeds=list(map(int,seeds)),metadata=meta,
                prediction_sha256=sha(output/'r09_predictions.npz'),
                interpretation='Matched T2 six-seed parent: same fold and same seed set, replacing each Product expert by its frozen R09 transfer output.')

def run_common(pack,c,x,y,names,fold,output):
    tr,va,it,st=[pack[k] for k in ('train','valid','inner_train','inner_stop')]
    # Fit the seventh expert only from honest inner-OOF parent components.
    _,beta_i,state_i,fit_i=afternoon.fit_common_error(x[it],y[it,1],names,c['inner_train'])
    specialist_stop,corr_stop=afternoon.apply_common_error(x[st],names,c['inner_stop'],beta_i,state_i)
    candidate_stop=seven_expert_time(c['inner_stop'][:,0],c['inner_stop'][:,1:],specialist_stop)
    alpha,alpha_meta=afternoon._alpha(y[st,1],candidate_stop,pack['parent_inner_stop'][:,1])

    # Refit the same frozen mechanism on outer-training OOF rows.
    _,beta,state,fit_meta=afternoon.fit_common_error(x[tr],y[tr,1],names,c['train'])
    specialist,correction=afternoon.apply_common_error(x[va],names,c['valid'],beta,state)
    candidate_time=seven_expert_time(c['valid'][:,0],c['valid'][:,1:],specialist)
    parent_time=pack['parent_valid'][:,1]
    final_time=parent_time+alpha*(candidate_time-parent_time)
    pred=compose(pack['parent_valid'],final_time)
    bm=metric(y[va],pack['parent_valid']);cm=metric(y[va],pred)
    candidate_metrics=metric(y[va],compose(pack['parent_valid'],candidate_time))

    old=c['valid'][:,1:]
    expert_err=old-y[va,1,None]
    specialist_err=specialist-y[va,1]
    corr=np.corrcoef(np.column_stack([expert_err,specialist_err]),rowvar=False)
    np.savez_compressed(output/'common_predictions.npz',valid=va,parent=pack['parent_valid'],pred=pred,
                        candidate_time=candidate_time,specialist=specialist,correction=correction)
    return dict(id='common_error_specialist',parent_metrics=bm,metrics=cm,delta=cm['score']-bm['score'],
                candidate_metrics=candidate_metrics,selected_alpha=alpha,alpha_selection=alpha_meta,
                inner_fit=fit_i,full_fit=fit_meta,residual_corr_with_old=corr[-1,:6].tolist(),
                prediction_sha256=sha(output/'common_predictions.npz'),
                interpretation='Seventh Product-space common-error specialist; inner-stop selects one shrinkage alpha and alpha=0 is exact T2 fallback.')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--island',choices=['seed8','r09','common'],required=True)
    ap.add_argument('--fold',choices=['dev0','dev1'],required=True);ap.add_argument('--artifact',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    start=time.monotonic();a.output.mkdir(parents=True,exist_ok=True)
    out=dict(status='failed',island=a.island,fold=a.fold,official_score=None,submission_zip_created=False)
    try:
        if not check_time(new=True):raise TimeoutError('No new task after 21:15 Shanghai')
        pack,c,m=load_pack(a.artifact,a.fold);x,y,groups,names=load_data(REPO,m)
        if a.island=='seed8':rec=run_seed8(pack,c,x,y,names,a.fold,a.output)
        elif a.island=='r09':rec=run_r09(pack,c,x,y,names,a.fold,a.output,m['identity']['seeds'])
        else:rec=run_common(pack,c,x,y,names,a.fold,a.output)
        out.update(status='completed',record=rec,parent_context=m['key'])
    except Exception:
        out['error']=traceback.format_exc()
    out['seconds']=time.monotonic()-start;write(a.output/'REPORT.json',out)
    print(json.dumps({k:out.get(k) for k in ('status','island','fold','seconds')}),flush=True)
    if out['status']!='completed':
        print(out.get('error',''),file=sys.stderr);return 1
    return 0
if __name__=='__main__':sys.exit(main())
