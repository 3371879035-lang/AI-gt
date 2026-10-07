from __future__ import annotations

"""Fourth branch: GRPO chooses a train-only consensus residual ensemble.

Several independently fitted residual views must agree on both log-target
coordinates before a bounded correction is allowed. This tests whether a
stable shared residual direction exists without relying on one learned gate.
Outer labels are scored in the main process only. Ten workers x two torch
threads provide the requested 20-thread layout.
"""

import hashlib, json, random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
DATA=Path(r"D:\AI+钢铁4\research\dual_oof5_v1\remote_package\dataset.npz")
PARENT=Path(r"D:\AI+钢铁4\research\dual_oof5_v1\remote_package\parents_w07")
SEED=20261005; WORKERS=10; THREADS=2; GROUP=4; SEGMENTS=8

def wmape(p,y): return np.abs(p-y).sum(0)/np.maximum(np.abs(y).sum(0),1e-12)

def view(x,tr,name):
    x=np.asarray(x,np.float32); tr=np.asarray(tr,np.float32); raw=x[:,:21]; t=tr[:,:21]; med=np.median(t,0,keepdims=True); mad=np.median(np.abs(t-med),0,keepdims=True); z=np.clip(np.nan_to_num((raw-med)/np.maximum(1.4826*mad,1e-4)),-8,8); e=1e-4
    d=np.c_[z[:,11]/(np.abs(z[:,1])+np.abs(z[:,2])+e),z[:,3]/(np.abs(z[:,0])+e),z[:,19]/(np.abs(z[:,5])+np.abs(z[:,10])+e),z[:,4]*z[:,14],z[:,17]/(np.abs(z[:,18])+e),z[:,9]/(np.abs(z[:,11])+e),z[:,8]/(np.abs(z[:,11])+e)]
    a=z[:,[0,3,5,7,10,12,14,16,18]]; b=z[:,[1,2,4,6,8,9,11,13,15,17,19,20]]
    if name=='raw': q=z
    elif name=='physical': q=np.c_[z,d]
    elif name=='process': q=np.c_[a,b,d,a[:,:1]*d[:,:1],b[:,4:5]*d[:,2:3]]
    else: q=np.c_[np.sign(z)*np.log1p(np.abs(z)),d]
    cat=np.c_[(x[:,21]<=1).astype(np.float32),(x[:,21]>1).astype(np.float32)]
    return np.c_[q,cat].astype(np.float32)

def enc(y,p,c):
    ly=np.log(np.maximum(y,1e-4)); lp=np.log(np.maximum(p,1e-4))
    if c=='independent': return (ly-lp).astype(np.float32)
    if c=='orthogonal': return np.c_[ly[:,1]-lp[:,1],(ly[:,0]-.35*ly[:,1])-(lp[:,0]-.35*lp[:,1])].astype(np.float32)
    return np.c_[.5*((ly[:,0]+ly[:,1])-(lp[:,0]+lp[:,1])),(ly[:,1]-ly[:,0])-(lp[:,1]-lp[:,0])].astype(np.float32)

def dec(c,p,coord):
    lp=np.log(np.maximum(p,1e-4))
    if coord=='independent': z=lp+c
    elif coord=='orthogonal': z=np.c_[lp[:,0]+c[:,1]+.35*c[:,0],lp[:,1]+c[:,0]]
    else: z=np.c_[lp[:,0]+c[:,0]-.5*c[:,1],lp[:,1]+c[:,0]+.5*c[:,1]]
    return np.exp(np.clip(z,-2,8)).astype(np.float64)

ARCHES=[{'view':v,'coord':c,'consensus':q,'gate':g,'bound':b}
        for v in ('raw','physical','process','log')
        for c in ('independent','orthogonal','level_contrast')
        for q in ('mean','median')
        for g in ('signed','tight','both')
        for b in (.006,.012)]

def worker(task):
    arch,xtr,ytr,ptr,xv,pv,seed=task; torch.set_num_threads(THREADS); np.random.seed(int(seed)); random.seed(int(seed)); torch.manual_seed(int(seed))
    a=view(xtr,xtr,arch['view']); b=view(xv,xtr,arch['view']); target=enc(ytr,ptr,arch['coord']); ta=torch.tensor(a); tb=torch.tensor(b); ty=torch.tensor(target)
    preds=[]
    for j in range(5):
        rng=np.random.default_rng(int(seed)+j); idx=rng.choice(len(a),len(a),replace=True); X=ta[idx]; Y=ty[idx]; lam=0.8
        gram=X.T@X+lam*torch.eye(X.shape[1]); coef=torch.linalg.solve(gram,X.T@Y); preds.append((tb@coef).numpy())
    stack=np.stack(preds); mean=stack.mean(0) if arch['consensus']=='mean' else np.median(stack,0); spread=stack.std(0); signed=np.sign(stack).mean(0)
    if arch['gate']=='signed': gate=(np.abs(signed).mean(1,keepdims=True)>=.6).astype(np.float32)
    elif arch['gate']=='tight': gate=np.exp(-30*spread.mean(1,keepdims=True)).astype(np.float32)
    else: gate=((np.abs(signed).mean(1,keepdims=True)>=.6)*np.exp(-30*spread.mean(1,keepdims=True))).astype(np.float32)
    corr=float(arch['bound'])*np.tanh(mean/float(arch['bound']))*gate
    return {'pred':dec(corr,pv,arch['coord']),'arch':arch,'agreement':float(gate.mean())}

def update(logits,opt,acts,old,rewards):
    r=torch.tensor(rewards,dtype=torch.float32)
    if float(r.std(unbiased=False))<1e-9:return {'skipped':True,'reason':'zero_variance'}
    adv=(r-r.mean())/(r.std(unbiased=False)+1e-8); lp=torch.log_softmax(logits,0)[torch.tensor(acts)]; ratio=torch.exp(lp-torch.tensor(old)); clip=ratio.clamp(.8,1.2); ent=torch.distributions.Categorical(logits=logits).entropy(); loss=-torch.minimum(ratio*adv,clip*adv).mean()-.003*ent; opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_([logits],1.0); opt.step(); return {'skipped':False,'loss':float(loss.detach()),'entropy':float(ent.detach()),'advantages':adv.tolist(),'ratio':ratio.detach().tolist()}

def fold(dev,X,y):
    p=np.load(PARENT/f'dev{dev}'/'predictions.npz',allow_pickle=True); ti=p['train_idx'].astype(int); vi=p['valid_idx'].astype(int); poof=p['train_oof'].astype(float); pvalid=p['valid_pred'].astype(float); rg=np.random.default_rng(SEED+dev); perm=rg.permutation(len(ti)); cut=int(.8*len(ti)); fp,vp=perm[:cut],perm[cut:]; xtr,ytr,ptr=X[ti[fp]],y[ti[fp]],poof[fp]; xv,yv,pv=X[ti[vp]],y[ti[vp]],poof[vp]; parent=wmape(pv,yv); logits=torch.zeros(len(ARCHES),requires_grad=True); opt=torch.optim.Adam([logits],lr=.12); temp=1.; forbidden=set(); fails=0; best=None; records=[]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for seg in range(SEGMENTS):
            l=logits.detach()/max(temp,.25)
            if forbidden:l[list(forbidden)]=-torch.inf
            gen=torch.Generator().manual_seed(SEED+dev*1000+seg*97); acts=torch.multinomial(torch.softmax(l,0),GROUP,replacement=False,generator=gen).tolist(); old=torch.log_softmax(l,0)[torch.tensor(acts)].tolist(); tasks=[(ARCHES[a],xtr,ytr,ptr,xv,pv,SEED+dev*10000+seg*100+j) for j,a in enumerate(acts)]; outs=list(pool.map(worker,tasks)); scored=[]; rewards=[]
            for a,o in zip(acts,outs):
                m=wmape(o['pred'],yv); gain=parent-m; reward=float(np.min(gain)+.35*np.mean(gain)); q={'action':a,'arch':ARCHES[a],'wmape':m.tolist(),'gain_vs_parent':gain.tolist(),'reward':reward,'agreement':o['agreement']}; scored.append(q); rewards.append(reward)
                if best is None or reward>best['reward']:best=q
            dual=any(np.all(np.asarray(q['gain_vs_parent'])>1e-5) for q in scored); fails=0 if dual else fails+1; temp=.55 if dual else 1.3
            if not dual:forbidden.update(acts)
            upd=update(logits,opt,acts,old,rewards); decision='deepen' if dual else ('branch' if fails<4 else 'stop'); rec={'dev':dev,'segment':seg,'actions':acts,'old_logp':old,'trials':scored,'update':upd,'decision':decision,'fails':fails,'temperature':temp,'grammar_sha256':hashlib.sha256(json.dumps(ARCHES,sort_keys=True).encode()).hexdigest()}; records.append(rec); (ROOT/f'dev{dev}_segment_{seg}.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2),encoding='utf-8')
            if decision=='stop':break
    tasks=[(best['arch'],X[ti],y[ti],poof,X[vi],pvalid,SEED+70000+dev*100+j) for j in range(4)]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool: pred=np.mean([q['pred'] for q in pool.map(worker,tasks)],axis=0)
    base=wmape(pvalid,y[vi]); cand=wmape(pred,y[vi]); gain=base-cand; out={'dev':dev,'inner_parent_wmape':parent.tolist(),'selected':best,'outer_parent_wmape':base.tolist(),'outer_candidate_wmape':cand.tolist(),'outer_gain':gain.tolist(),'both_positive':bool(np.all(gain>1e-5)),'segments':len(records),'failed_segments':fails,'outer_labels_scored_in_main_only':True}; (ROOT/f'dev{dev}_RESULT.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8'); return out

def main():
    ROOT.mkdir(parents=True,exist_ok=True); z=np.load(DATA,allow_pickle=True); X,y=z['X'].astype(np.float32),z['y'].astype(np.float32); source={'schema':'consensus_dream_grpo_freeze_v1','data_sha256':hashlib.sha256(DATA.read_bytes()).hexdigest(),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'workers':WORKERS,'threads_per_worker':THREADS,'effective_threads':WORKERS*THREADS,'grammar_size':len(ARCHES),'official_feedback_used':False,'test_labels_used':False,'external_pretrained_used':False,'zip_created':False}; (ROOT/'FREEZE.json').write_text(json.dumps(source,ensure_ascii=False,indent=2),encoding='utf-8'); results=[fold(d,X,y) for d in range(3)]; passed=bool(all(q['both_positive'] for q in results)); out={'schema':'consensus_dream_grpo_result_v1','status':'COMPLETED_DUAL_GATE' if passed else 'COMPLETED_RESEARCH_ONLY_NO_GATE','results':results,'all_three_dual_positive':passed,'candidate_zip_created':False,'source':source}; (ROOT/'RESULT.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8'); (ROOT/'REFLECTION.json').write_text(json.dumps({'schema':'consensus_dream_reflection_v1','status':out['status'],'all_three_dual_positive':passed,'why':'This branch required independent residual views to agree in both target coordinates before correction. It changes the representation from local neighborhoods and a neural gate to bootstrap consensus.','next':'If this branch fails, stop this four-branch attempt and review data/parent provenance before further compute.'},ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps({'status':out['status'],'outer_gain':[q['outer_gain'] for q in results]},ensure_ascii=False))

if __name__=='__main__':main()
