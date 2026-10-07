"""GPU-ready attention + gated-MoE dual-target residual diagnostic.

Independent architecture family: scalar process variables become tokens, a
small Transformer encoder mixes them, and a gated mixture of four experts
predicts two log residuals (iron and time) to the recorded parent.  The fit
fold is the only source of labels/statistics.  This is diagnostic until the
parent capsule is rebuilt as nested OOF.
"""
from __future__ import annotations
import argparse, hashlib, json, os, random, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn

def sha(p: Path) -> str:
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20), b""): h.update(b)
    return h.hexdigest()

class AttnMoE(nn.Module):
    def __init__(self, n_features=22, d=64, experts=4, heads=4):
        super().__init__()
        self.token=nn.Linear(1,d)
        self.pos=nn.Parameter(torch.zeros(1,n_features+1,d))
        layer=nn.TransformerEncoderLayer(d_model=d,nhead=heads,dim_feedforward=2*d,
            dropout=.08,activation="gelu",batch_first=True,norm_first=True)
        self.enc=nn.TransformerEncoder(layer,num_layers=2)
        self.norm=nn.LayerNorm(d)
        self.gate=nn.Linear(d,experts)
        self.experts=nn.ModuleList([nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,2)) for _ in range(experts)])
        self.parent=nn.Linear(2,d)
    def forward(self,x,parent_log):
        # Parent is a token, so target-specific residuals can condition on it.
        t=self.token(x.unsqueeze(-1)); pt=self.parent(parent_log).unsqueeze(1)
        h=self.enc(torch.cat([t,pt],1)+self.pos[:,:x.shape[1]+1]); h=self.norm(h.mean(1))
        w=torch.softmax(self.gate(h),-1); vals=torch.stack([e(h) for e in self.experts],1)
        return (w.unsqueeze(-1)*vals).sum(1)

def load_fold(caps: Path, dev: int, fold: int):
    z=np.load(caps/f"dev{dev}.npz",allow_pickle=False)
    tr=z[f"fold_train_{fold}"].astype(np.int64); ho=z[f"fold_hold_{fold}"].astype(np.int64)
    if set(tr.tolist())&set(ho.tolist()) or len(set(tr.tolist()))!=len(tr): raise ValueError("invalid fold")
    X=z["X_fit"].astype(np.float32); y=z["y_fit"].astype(np.float32); p=z["parent_fit_oof"].astype(np.float32)
    if not(np.isfinite(X).all() and np.isfinite(y).all() and np.isfinite(p).all()): raise ValueError("nonfinite")
    c=X[tr].mean(0); s=X[tr].std(0); s=np.where(s>1e-8,s,1.).astype(np.float32)
    pc=np.log(np.maximum(p[tr],1e-6)).mean(0); ps=np.log(np.maximum(p[tr],1e-6)).std(0); ps=np.where(ps>1e-8,ps,1.).astype(np.float32)
    return z,tr,ho,X,y,p,c,s,pc.astype(np.float32),ps.astype(np.float32)

def wmape(a,b): return np.abs(a-b).sum(0)/np.maximum(np.abs(b).sum(0),1e-12)

def run(caps: Path, dev: int, fold: int, out: Path, epochs: int, seed: int, batch: int, device: str):
    z,tr,ho,X,y,p,c,s,pc,ps=load_fold(caps,dev,fold)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    devic=torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    if devic.type=="cuda": torch.cuda.manual_seed_all(seed)
    model=AttnMoE(X.shape[1]).to(devic); opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=2e-4)
    xx=torch.tensor((X[tr]-c)/s,dtype=torch.float32); pp=torch.tensor((np.log(np.maximum(p[tr],1e-6))-pc)/ps,dtype=torch.float32); yy=torch.tensor(y[tr],dtype=torch.float32); lp=torch.log(torch.clamp(torch.tensor(p[tr],dtype=torch.float32),min=1e-6));
    n=len(tr); curves=[]; started=time.time()
    for ep in range(1,epochs+1):
        model.train(); order=torch.randperm(n); losses=[]
        for j in range(0,n,batch):
            idx=order[j:j+batch]; d=model(xx[idx].to(devic),pp[idx].to(devic)); pred=torch.exp(torch.clamp(lp[idx].to(devic)+torch.clamp(d,-.20,.20),-3,8))
            # Fit-only dual WMAPE surrogate; true-y denominator is fit labels.
            loss=(torch.abs(pred-yy[idx].to(devic))/torch.clamp(torch.abs(yy[idx].to(devic)),1e-4)).mean()+.05*torch.nn.functional.smooth_l1_loss(d,torch.log(torch.clamp(yy[idx].to(devic),1e-6))-lp[idx].to(devic))
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),3.); opt.step(); losses.append(float(loss.detach().cpu()))
        curves.append({"epoch":ep,"fit_loss":float(np.mean(losses)),"device":str(devic),"hold_labels_used":False})
    model.eval()
    with torch.no_grad():
        qx=torch.tensor((X[ho]-c)/s,dtype=torch.float32).to(devic); qparent=torch.tensor((np.log(np.maximum(p[ho],1e-6))-pc)/ps,dtype=torch.float32).to(devic)
        qpred=torch.exp(torch.clamp(torch.tensor(np.log(np.maximum(p[ho],1e-6)),dtype=torch.float32).to(devic)+torch.clamp(model(qx,qparent),-.20,.20),-3,8)).cpu().numpy()
        fpred=torch.exp(torch.clamp(lp.to(devic)+torch.clamp(model(xx.to(devic),pp.to(devic)),-.20,.20),-3,8)).cpu().numpy()
    out.mkdir(parents=True,exist_ok=True); np.save(out/"hold_prediction.npy",qpred); np.save(out/"fit_prediction.npy",fpred); torch.save({"model":model.state_dict(),"optimizer":opt.state_dict(),"torch_rng":torch.get_rng_state(),"numpy_rng":np.random.get_state(),"python_rng":random.getstate()},out/"checkpoint.pt")
    (out/"CURVES.json").write_text(json.dumps(curves,indent=2),encoding="utf-8")
    # This comparison is deliberately after fitting and is local diagnostic
    # evidence only; hold labels never enter the optimizer or feature map.
    diag={"candidate_wmape":wmape(qpred,y[ho]).tolist(),"parent_wmape":wmape(p[ho],y[ho]).tolist()}
    diag["delta_wmape"]=(np.asarray(diag["candidate_wmape"])-np.asarray(diag["parent_wmape"])).tolist()
    (out/"HOLD_DIAGNOSTIC_LOCAL_ONLY.json").write_text(json.dumps(diag,indent=2),encoding="utf-8")
    meta={"schema":"attn_moe_dual_v1","scientific_label":"single_selection_diagnostic","dev":dev,"fold":fold,"seed":seed,"epochs":epochs,"batch":batch,"device":str(devic),"fit_count":len(tr),"hold_count":len(ho),"fit_idx":tr.tolist(),"hold_idx":ho.tolist(),"fit_labels_used":True,"hold_labels_supplied_to_training":False,"query_labels_loaded":False,"nested_oof":False,"caps_sha256":sha(caps/f"dev{dev}.npz"),"source_sha256":sha(Path(__file__)),"duration_seconds":time.time()-started,"architecture":"scalar_tokens+2layer_self_attention+4expert_gated_moe+dual_log_residual"}
    (out/"MANIFEST.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    return meta

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--caps",type=Path,required=True); ap.add_argument("--dev",type=int,default=0); ap.add_argument("--fold",type=int,default=0); ap.add_argument("--out",type=Path,required=True); ap.add_argument("--epochs",type=int,default=20); ap.add_argument("--seed",type=int,default=251005); ap.add_argument("--batch",type=int,default=128); ap.add_argument("--device",default="")
    a=ap.parse_args(); print(json.dumps(run(a.caps,a.dev,a.fold,a.out,a.epochs,a.seed,a.batch,a.device),ensure_ascii=False,indent=2))
if __name__=="__main__": main()
