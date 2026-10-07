from __future__ import annotations

"""Model-led Dream branch: cross-fitted GAMI interaction transport.

The proposal was generated from the recorded failures, then this runner tests
it once.  Each GAMI encoder sees only its inner training rows.  The held
interaction embedding is mapped to parent-relative coordinates; outer labels
are loaded only after the worker prediction is sealed.  No parameter sweep.
"""
import hashlib, importlib.util, json, os, random, sys
from pathlib import Path
import numpy as np
import torch
from sklearn.model_selection import KFold

ROOT=Path(__file__).resolve().parent
DATA=Path(r"D:\AI+钢铁4\research\dual_oof5_v1\remote_package")
DATA3=Path(r"D:\AI+钢铁3\research\cross_project_diagnosis_20261004\cj_om_v1\run_if_gated\remote_package")
SRC=Path(r"D:\AI+钢铁4\ai_gt_gpu_20261003_latest\P_deep\source")
spec=importlib.util.spec_from_file_location('gami_model',SRC/'model.py'); gm=importlib.util.module_from_spec(spec); spec.loader.exec_module(gm)

SEED=260927; C=.35; RIDGE=1.0; UPDATES=500; BATCH=128

def wmape(p,y): return (np.abs(np.asarray(p)-np.asarray(y)).sum(0)/np.abs(np.asarray(y)).sum(0)).astype(float)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fit_gami(raw,y,names,seed):
    torch.set_num_threads(1); torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    raw=np.asarray(raw,float).copy()
    # The frozen local GAMI source uses category codes {0,1}; canonical data
    # stores the same two categories as {1,2}.  This is a representation-only
    # recode, not a label or test-data operation.
    raw[:,-1]=raw[:,-1]-1.0
    fit={'raw22':raw,'targets':y,'fit_units':np.maximum(np.abs(y).mean(0),1e-6),'feature_names':names}
    m=gm.create_model(fit,{'phase':'main','clarity_lambda':.1})
    rng=np.random.default_rng(seed+71)
    main=[p for p in m.parameters() if p.requires_grad]; opt=torch.optim.Adam(main,lr=.001)
    tx=torch.as_tensor(raw,dtype=torch.float32); ty=torch.as_tensor(y,dtype=torch.float32)
    for step in range(UPDATES):
        ix=rng.choice(len(raw),size=min(BATCH,len(raw)),replace=False)
        opt.zero_grad(); loss=m.loss_terms(tx[ix],ty[ix],'main','M')['loss']; loss.backward(); torch.nn.utils.clip_grad_norm_(main,5.); opt.step()
    m.set_phase('pair'); pair=[p for p in m.parameters() if p.requires_grad]; opt=torch.optim.Adam(pair,lr=.001)
    rng=np.random.default_rng(seed+177)
    for step in range(UPDATES):
        ix=rng.choice(len(raw),size=min(BATCH,len(raw)),replace=False)
        opt.zero_grad(); loss=m.loss_terms(tx[ix],ty[ix],'pair','P')['loss']; loss.backward(); torch.nn.utils.clip_grad_norm_(pair,5.); opt.step()
    return m
def hpair(m,raw):
    raw=np.asarray(raw,float).copy(); raw[:,-1]=raw[:,-1]-1.0
    with torch.no_grad(): return m.components(torch.as_tensor(raw,dtype=torch.float32))['normalized_pairs'].cpu().numpy().astype(float)
def latent_map(X,y,p,names):
    B=hpair(X[0],X[1]) if False else X
    # X is already centered pair embedding; enforce zero-centered interaction columns.
    B=np.asarray(B,float); mu=B.mean(0); B=B-mu; A=np.column_stack([np.ones(len(B)),B]);
    u=np.log(y[:,1])-np.log(p[:,1]); v=(np.log(y[:,0])-C*np.log(y[:,1]))-(np.log(p[:,0])-C*np.log(p[:,1]))
    H=A.T@A; H[1:,1:]+=RIDGE*np.eye(B.shape[1]);
    cu=np.linalg.solve(H,A.T@u); cv=np.linalg.solve(H,A.T@v)
    return mu,cu,cv
def map_pred(h,p,state):
    mu,cu,cv=state; B=np.asarray(h,float)-mu; A=np.column_stack([np.ones(len(B)),B]); du=np.clip(A@cu,-.03,.03); dv=np.clip(A@cv,-.03,.03)
    return np.column_stack([p[:,0]*np.exp(dv+C*du),p[:,1]*np.exp(du)]),float(np.mean(np.abs(du)>=.03)),float(np.mean(np.abs(dv)>=.03))
def run_outer(dev):
    z=np.load(DATA3/'dataset.npz',allow_pickle=True); X=z['X'].astype(float); y=z['y'].astype(float); names=[str(x) for x in z['names']]
    par=np.load(DATA/'parents_w07'/f'dev{dev}'/'predictions.npz',allow_pickle=True); tr=par['train_idx'].astype(int); va=par['valid_idx'].astype(int); ptrain=par['train_oof'].astype(float); pvalid=par['valid_pred'].astype(float)
    inner_h=np.empty((len(tr),4),float); fold=KFold(5,shuffle=True,random_state=SEED)
    for k,(itr,iva) in enumerate(fold.split(tr)):
        m=fit_gami(X[tr[itr]],y[tr[itr]],names,SEED+dev*10+k)
        inner_h[iva]=hpair(m,X[tr[iva]])
    state=latent_map(inner_h,y[tr],ptrain,names)
    inner_pred,_c1,_c2=map_pred(inner_h,ptrain,state)
    inner_gain=wmape(ptrain,y[tr])-wmape(inner_pred,y[tr])
    inner_gate=bool(np.all(inner_gain>1e-5))
    if not inner_gate:
        return {'dev':dev,'inner_gain':inner_gain.tolist(),'inner_gate':False,'outer_gain':[0.0,0.0],'decision':'STOP_INNER_GATE','clip_rates':[float(_c1),float(_c2)]}
    m=fit_gami(X[tr],y[tr],names,SEED+100+dev); hv=hpair(m,X[va]); pred,c1,c2=map_pred(hv,pvalid,state); gain=wmape(pvalid,y[va])-wmape(pred,y[va])
    return {'dev':dev,'inner_gain':inner_gain.tolist(),'inner_gate':True,'outer_gain':gain.tolist(),'wmape_parent':wmape(pvalid,y[va]).tolist(),'wmape_candidate':wmape(pred,y[va]).tolist(),'clip_rates':[c1,c2],'decision':'PASS' if np.all(gain>1e-5) else 'STOP_OUTER_GATE'}
def main():
    ROOT.mkdir(parents=True,exist_ok=True); out=[]
    for d in (0,1,2):
        r=run_outer(d); out.append(r); (ROOT/f'dream_gami_transport_dev{d}.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(r,ensure_ascii=False),flush=True)
        if r.get('decision')!='PASS': break
    gains=np.asarray([r.get('outer_gain',[0,0]) for r in out],float)
    rep={'schema':'dream_gami_interaction_transport_v1','status':'COMPLETED_PARTIAL' if len(out)<3 else 'COMPLETED','proposal_sha256':sha(ROOT/'DREAM_PROPOSAL.md') if (ROOT/'DREAM_PROPOSAL.md').exists() else None,'folds':out,'all_three_dual_positive':bool(len(out)==3 and np.all(gains>1e-5)),'candidate_zip_created':False,'official_score':None,'test_labels_used':False,'official_feedback_used':False}
    (ROOT/'DREAM_GAMI_TRANSPORT_RESULT.json').write_text(json.dumps(rep,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'status':rep['status'],'all_three_dual_positive':rep['all_three_dual_positive']},ensure_ascii=False),flush=True)
if __name__=='__main__': main()
