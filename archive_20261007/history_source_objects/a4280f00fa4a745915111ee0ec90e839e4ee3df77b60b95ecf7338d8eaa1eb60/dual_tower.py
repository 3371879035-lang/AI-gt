"""Fold-local dual-target interaction diagnostic.

Feature and parent towers are fused by concatenation and elementwise
interaction.  The final head starts at zero (parent anchor) and predicts both
iron and time residuals from fold-train rows only.  This is deliberately a
different structure from the Time-only warm expert line.
"""
from __future__ import annotations
import argparse, hashlib, json, os, random, time
from pathlib import Path
os.environ.setdefault('CUDA_VISIBLE_DEVICES','')
os.environ.setdefault('OMP_NUM_THREADS','20'); os.environ.setdefault('MKL_NUM_THREADS','20')
import numpy as np
import torch
from torch import nn

ROOT=Path(r'D:\AI+钢铁4\research\overnight_cpu_20261005\dual_tower_diag_v1')
CAP=Path(r'D:\AI+钢铁4\research\overnight_cpu_20261005\strict_projection_v18\caps\dev0.npz')

class DualTower(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.x_tower=nn.Sequential(nn.Linear(22,width),nn.LayerNorm(width),nn.GELU(),nn.Linear(width,32),nn.GELU())
        self.p_tower=nn.Sequential(nn.Linear(2,32),nn.LayerNorm(32),nn.GELU())
        self.fuse=nn.Sequential(nn.Linear(32+32+32,64),nn.GELU(),nn.Linear(64,32),nn.GELU())
        self.head=nn.Linear(32,2)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
    def forward(self,x,p):
        a=self.x_tower(x); b=self.p_tower(p)
        z=torch.cat([a,b,a*b],dim=1)
        return self.head(self.fuse(z))

def sha(p):
    h=hashlib.sha256();
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--epochs',type=int,default=40); ap.add_argument('--seed',type=int,default=251005); args=ap.parse_args()
    torch.set_num_threads(20); torch.set_num_interop_threads(1)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    cap=np.load(CAP,allow_pickle=False); tr=cap['fold_train_0']; ho=cap['fold_hold_0']; X=cap['X_fit'].astype(np.float64); Y=cap['y_fit'].astype(np.float64); P=cap['parent_fit_oof'].astype(np.float64)
    if len(tr)!=733 or len(ho)!=367 or set(tr.tolist())&set(ho.tolist()): raise ValueError('bad fold')
    xmu=X[tr].mean(0); xsd=np.where(X[tr].std(0)>1e-8,X[tr].std(0),1.); pmu=P[tr].mean(0); psd=np.where(P[tr].std(0)>1e-8,P[tr].std(0),1.)
    xx=torch.tensor((X[tr]-xmu)/xsd,dtype=torch.float32); pp=torch.tensor((P[tr]-pmu)/psd,dtype=torch.float32); yy=torch.tensor((Y[tr]-P[tr]),dtype=torch.float32)
    # Target scales are train-only and prevent iron's larger physical values
    # from drowning time while retaining a two-target correction objective.
    scale=torch.tensor(np.maximum(np.mean(np.abs(Y[tr]),axis=0),1e-8),dtype=torch.float32)
    model=DualTower(); opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4); rng=np.random.default_rng(args.seed)
    args.out.mkdir(parents=True,exist_ok=True); (args.out/'CONFIG.json').write_text(json.dumps({'schema':'dual_tower_diag_v1','dev':0,'fold':0,'fit_count':733,'hold_count':367,'seed':args.seed,'planned_epochs':args.epochs,'effective_threads':20,'memory_reserve_gib':5,'hold_labels_supplied_to_training':False,'query_truth_used':False,'external_weights_used':False,'architecture':'x_tower + parent_tower + elementwise interaction + dual residual head'},ensure_ascii=False,indent=2),encoding='utf-8')
    curves=[]; started=time.time()
    for ep in range(1,args.epochs+1):
        order=rng.permutation(len(tr)); losses=[]
        for st in range(0,len(tr),128):
            ids=torch.tensor(order[st:st+128],dtype=torch.long); opt.zero_grad(set_to_none=True); r=model(xx[ids],pp[ids]); loss=(torch.abs(r-yy[ids])/scale).mean(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.); opt.step(); losses.append(float(loss.detach()))
        with torch.no_grad(): train_res=model(xx,pp).numpy(); train_wm=np.abs((P[tr]+train_res)-Y[tr]).sum(0)/np.abs(Y[tr]).sum(0)
        curves.append({'epoch':ep,'train_objective':float(np.mean(losses)),'train_wmape_iron':float(train_wm[0]),'train_wmape_time':float(train_wm[1]),'hold_labels_used':False})
    import joblib
    joblib.dump({'schema':'dual_tower_diag_v1_model','state_dict':{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()},'xmu':xmu,'xsd':xsd,'pmu':pmu,'psd':psd},args.out/'model.joblib'); torch.save(opt.state_dict(),args.out/'optimizer.pt');
    rng_state={'python':str(random.getstate()),'numpy':np.random.get_state()[1].tolist(),'generator':rng.bit_generator.state,'torch':torch.get_rng_state().tolist()}; (args.out/'RNG.json').write_text(json.dumps(rng_state,default=str),encoding='utf-8'); (args.out/'CURVES.json').write_text(json.dumps(curves,indent=2),encoding='utf-8')
    np.save(args.out/'hold_prediction.npy',np.column_stack([P[ho]])) if False else None
    manifest={'schema':'dual_tower_diag_v1_manifest','source_sha256':sha(Path(__file__)),'capsule_sha256':sha(CAP),'fit_idx':tr.tolist(),'hold_idx':ho.tolist(),'hold_labels_supplied_to_training':False,'query_truth_used':False,'effective_threads':20,'duration_seconds':time.time()-started,'actual_epochs':args.epochs,'status':'COMPLETED_DIAGNOSTIC_ONLY'}; (args.out/'MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(manifest,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
