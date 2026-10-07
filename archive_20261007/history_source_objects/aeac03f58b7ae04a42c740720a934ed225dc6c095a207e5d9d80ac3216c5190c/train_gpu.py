"""Calibrated residual/convex-blend dual-target model (v22).

An inner fit-only A/B split trains residual and direct-log candidates, then
freezes them and learns per-target simplex weights over parent/residual/direct
on the B half. This avoids forcing a fixed residual scale.
"""
from __future__ import annotations
import argparse, hashlib, json, random, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn

def sha(p:Path)->str:
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

class Candidates(nn.Module):
    def __init__(self,nf=22):
        super().__init__(); h=48
        self.res=nn.Sequential(nn.Linear(nf,h),nn.SiLU(),nn.LayerNorm(h),nn.Linear(h,h),nn.SiLU(),nn.Linear(h,2))
        self.direct=nn.Sequential(nn.Linear(nf,h),nn.SiLU(),nn.Linear(h,2))
        self.blend_logits=nn.Parameter(torch.tensor([[2.2,0.0,-1.0],[2.2,0.0,-1.0]],dtype=torch.float32))
    def components(self,x,lp): return lp,lp+torch.clamp(self.res(x),-.25,.25),self.direct(x)
    def forward(self,x,lp):
        a,b,c=self.components(x,lp); w=torch.softmax(self.blend_logits,dim=-1)
        return w[None,:,0]*a+w[None,:,1]*b+w[None,:,2]*c
    def weights(self): return torch.softmax(self.blend_logits,dim=-1).detach().cpu().numpy()

def load_fold(caps:Path,dev:int,fold:int):
    z=np.load(caps/f'dev{dev}.npz',allow_pickle=False); tr=z[f'fold_train_{fold}'].astype(np.int64); ho=z[f'fold_hold_{fold}'].astype(np.int64)
    if set(tr.tolist())&set(ho.tolist()) or len(set(tr.tolist()))!=len(tr): raise ValueError('invalid fold')
    X=z['X_fit'].astype(np.float32); y=z['y_fit'].astype(np.float32); p=z['parent_fit_oof'].astype(np.float32)
    if not(np.isfinite(X).all() and np.isfinite(y).all() and np.isfinite(p).all()): raise ValueError('nonfinite')
    c=X[tr].mean(0); s=X[tr].std(0); s=np.where(s>1e-8,s,1.).astype(np.float32)
    return z,tr,ho,X,y,p,c,s

def wmape(a,b): return np.abs(a-b).sum(0)/np.maximum(np.abs(b).sum(0),1e-12)

def run(caps:Path,dev:int,fold:int,out:Path,epochs:int,cal_steps:int,seed:int,batch:int,device:str):
    z,tr,ho,X,y,p,c,s=load_fold(caps,dev,fold); rng=np.random.RandomState(seed+37*dev+fold)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    dv=torch.device(device if device else ('cuda' if torch.cuda.is_available() else 'cpu'))
    if dv.type=='cuda': torch.cuda.manual_seed_all(seed)
    perm=rng.permutation(len(tr)); cut=max(1,int(.70*len(tr))); ia,ib=perm[:cut],perm[cut:]
    x=torch.tensor((X[tr]-c)/s); lp=torch.log(torch.clamp(torch.tensor(p[tr]),min=1e-6)); yy=torch.tensor(y[tr])
    model=Candidates(X.shape[1]).to(dv); opt=torch.optim.AdamW([q for n,q in model.named_parameters() if n!='blend_logits'],lr=5e-4,weight_decay=3e-4)
    curves=[]; started=time.time(); model.train()
    for ep in range(1,epochs+1):
        order=ia[torch.randperm(len(ia))]; ls=[]
        for j in range(0,len(order),batch):
            idx=torch.tensor(order[j:j+batch],dtype=torch.long)
            pred=model(x[idx].to(dv),lp[idx].to(dv)); targ=yy[idx].to(dv)
            loss=(torch.abs(torch.exp(torch.clamp(pred,-3,8))-targ)/torch.clamp(torch.abs(targ),1e-4)).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),3.); opt.step(); ls.append(float(loss.detach().cpu()))
        curves.append({'epoch':ep,'fit_a_loss':float(np.mean(ls)),'calibration_holdout_labels_used':False})
    for n,q in model.named_parameters(): q.requires_grad=('blend_logits'==n)
    calopt=torch.optim.Adam([model.blend_logits],lr=.08); model.eval()
    bix=torch.tensor(ib,dtype=torch.long); bxx=x[bix].to(dv); blp=lp[bix].to(dv); by=yy[bix].to(dv)
    with torch.no_grad(): ca,cb,cc=model.components(bxx,blp)
    for _ in range(cal_steps):
        w=torch.softmax(model.blend_logits,dim=-1); pred=w[None,:,0]*ca+w[None,:,1]*cb+w[None,:,2]*cc
        loss=(torch.abs(torch.exp(torch.clamp(pred,-3,8))-by)/torch.clamp(torch.abs(by),1e-4)).mean()
        calopt.zero_grad(set_to_none=True); loss.backward(); calopt.step()
    with torch.no_grad():
        hx=torch.tensor((X[ho]-c)/s).to(dv); hlog=torch.log(torch.clamp(torch.tensor(p[ho]),min=1e-6)).to(dv); ha,hb,hc=model.components(hx,hlog); w=torch.softmax(model.blend_logits,dim=-1); hp=torch.exp(torch.clamp(w[None,:,0]*ha+w[None,:,1]*hb+w[None,:,2]*hc,-3,8)).cpu().numpy()
    out.mkdir(parents=True,exist_ok=True); np.save(out/'hold_prediction.npy',hp)
    torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'calibrator':calopt.state_dict(),'torch_rng':torch.get_rng_state(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate()},out/'checkpoint.pt')
    (out/'CURVES.json').write_text(json.dumps(curves,indent=2),encoding='utf-8')
    diag={'candidate_wmape':wmape(hp,y[ho]).tolist(),'parent_wmape':wmape(p[ho],y[ho]).tolist()}; diag['delta_wmape']=(np.asarray(diag['candidate_wmape'])-np.asarray(diag['parent_wmape'])).tolist(); diag['blend_weights']=model.weights().tolist(); (out/'HOLD_DIAGNOSTIC_LOCAL_ONLY.json').write_text(json.dumps(diag,indent=2),encoding='utf-8')
    meta={'schema':'calibrated_blend_v22','scientific_label':'single_selection_diagnostic','dev':dev,'fold':fold,'seed':seed,'epochs':epochs,'cal_steps':cal_steps,'device':str(dv),'fit_count':len(tr),'inner_a_count':len(ia),'inner_b_count':len(ib),'hold_count':len(ho),'fit_idx':tr.tolist(),'hold_idx':ho.tolist(),'fit_labels_used':True,'hold_labels_supplied_to_training':False,'query_labels_loaded':False,'nested_oof':False,'calibration':'fit_only_A_train_B_simplex_weights','caps_sha256':sha(caps/f'dev{dev}.npz'),'source_sha256':sha(Path(__file__)),'duration_seconds':time.time()-started,'architecture':'bounded_residual+direct_log+learned_convex_simplex'}
    (out/'MANIFEST.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8'); return meta

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--caps',type=Path,required=True); ap.add_argument('--dev',type=int,default=0); ap.add_argument('--fold',type=int,default=0); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--epochs',type=int,default=30); ap.add_argument('--cal-steps',type=int,default=100); ap.add_argument('--seed',type=int,default=251005); ap.add_argument('--batch',type=int,default=128); ap.add_argument('--device',default=''); a=ap.parse_args(); print(json.dumps(run(a.caps,a.dev,a.fold,a.out,a.epochs,a.cal_steps,a.seed,a.batch,a.device),ensure_ascii=False,indent=2))
if __name__=='__main__': main()
