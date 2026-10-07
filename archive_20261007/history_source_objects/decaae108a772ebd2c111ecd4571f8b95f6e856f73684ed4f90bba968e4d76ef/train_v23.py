"""Model-led structure expansion v23.

The replay controller selects combinations of feature transforms, interaction
edges and dual-head decoders from a frozen grammar.  Each selected graph is
freshly initialized and trained on the fold-train portion; hold labels are
read only by the parent scorer after the prediction is sealed.  This is a
bounded Dream-RSI-style search, not arbitrary code generation.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn

SOURCE = Path(__file__).resolve()

def sha_obj(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def sha_file(p: Path):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def wmape(pred, y):
    return np.abs(pred-y).sum(0) / np.maximum(np.abs(y).sum(0), 1e-12)

def transform_np(x, spec, mean, std):
    z = (x-mean)/std
    out = [z]
    if spec['transform'] in ('pair', 'nonlinear'):
        # The released v23 capsule has 13 fit-local tokens.  Both edge families
        # therefore stay within that frozen feature space; no hidden test/raw
        # columns are introduced by the structure search.
        pairs = ((0,1),(2,3),(5,6),(10,11)) if spec['edge_family']=='local' else ((5,7),(8,9),(10,11),(3,4))
        out.append(np.stack([z[:,i]*z[:,j] for i,j in pairs], 1))
    if spec['transform'] == 'nonlinear':
        out.extend([np.tanh(z), np.sign(z)*np.sqrt(np.abs(z)+1e-5)])
    return np.concatenate(out, 1).astype(np.float32)

class DreamNet(nn.Module):
    def __init__(self, nf, spec):
        super().__init__(); h=int(spec['width']); self.spec=spec
        self.stem=nn.Sequential(nn.Linear(nf,h),nn.LayerNorm(h),nn.SiLU(),nn.Linear(h,h),nn.SiLU())
        if spec['head']=='split':
            self.hi=nn.Sequential(nn.Linear(h,h//2),nn.SiLU(),nn.Linear(h//2,1)); self.ht=nn.Sequential(nn.Linear(h,h//2),nn.SiLU(),nn.Linear(h//2,1))
        else:
            self.head=nn.Linear(h,2)
    def forward(self,x,lp):
        q=self.stem(x)
        if self.spec['head']=='split': r=torch.cat([self.hi(q),self.ht(q)],1)
        else: r=self.head(q)
        if self.spec['head']=='contrast': return lp + 0.16*torch.tanh(r)
        return r

def train_one(Xtr,ytr,ptr,Xho,pho,spec,seed,epochs,device,out):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    mean=Xtr.mean(0); std=np.where(Xtr.std(0)>1e-8,Xtr.std(0),1.).astype(np.float32)
    xa=transform_np(Xtr,spec,mean,std); xh=transform_np(Xho,spec,mean,std)
    dv=torch.device(device if device else ('cuda' if torch.cuda.is_available() else 'cpu'))
    model=DreamNet(xa.shape[1],spec).to(dv); opt=torch.optim.AdamW(model.parameters(),lr=float(spec['lr']),weight_decay=3e-4)
    # Keep the fit tensors resident on the selected accelerator.  The previous
    # version copied every mini-batch from CPU, which made the GPU appear idle.
    x=torch.tensor(xa,device=dv); lp=torch.log(torch.clamp(torch.tensor(ptr,device=dv),1e-6)); yy=torch.tensor(ytr,device=dv)
    model.train(); curves=[]
    for ep in range(epochs):
        order=torch.randperm(len(x)); losses=[]
        for j in range(0,len(x),512):
            ix=order[j:j+512]; pred=model(x[ix],lp[ix]); tgt=yy[ix]
            loss=(torch.abs(torch.exp(torch.clamp(pred,-3,8))-tgt)/torch.clamp(torch.abs(tgt),1e-4)).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),3.); opt.step(); losses.append(float(loss.detach().cpu()))
        if ep in (0,epochs//2,epochs-1): curves.append({'epoch':ep+1,'loss':float(np.mean(losses))})
    model.eval()
    with torch.no_grad(): pred=torch.exp(torch.clamp(model(torch.tensor(xh).to(dv),torch.log(torch.clamp(torch.tensor(pho),1e-6)).to(dv)),-3,8)).cpu().numpy()
    out.mkdir(parents=True,exist_ok=True)
    torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if dv.type=='cuda' else None,'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),'spec':spec,'seed':seed},out/'checkpoint.pt')
    (out/'CURVES.json').write_text(json.dumps(curves,indent=2),encoding='utf-8')
    return pred, {'device':str(dv),'feature_dim':int(xa.shape[1]),'restore_saved':True,'source_sha256':sha_file(SOURCE)}

GRAMMAR=[{'transform':t,'edge_family':e,'head':h,'width':w,'lr':lr} for t in ('base','pair','nonlinear') for e in ('local','process') for h in ('shared','split','contrast') for w in (64,128,256) for lr in (3e-4,8e-4)]

class DreamController:
    def __init__(self,seed): self.r=np.random.default_rng(seed); self.obs=[]; self.step=0
    def propose(self,n):
        valid=[o for o in self.obs if o.get('observed') and o.get('gain') is not None]
        if valid: valid.sort(key=lambda o:float(np.mean(o['gain'])),reverse=True); anchor=copy.deepcopy(valid[0]['spec']); mode='feedback_mutation'
        else: anchor=None; mode='seed_exploration'
        chosen=[]; seen=set()
        while len(chosen)<n:
            if anchor is None or self.r.random()<.5: spec=copy.deepcopy(GRAMMAR[int(self.r.integers(len(GRAMMAR)))])
            else:
                spec=copy.deepcopy(anchor); key=self.r.choice(['transform','edge_family','head','width','lr'])
                vals={'transform':['base','pair','nonlinear'],'edge_family':['local','process'],'head':['shared','split','contrast'],'width':[32,64],'lr':[3e-4,8e-4]}[key]; spec[key]=vals[int(self.r.integers(len(vals)))]
            k=json.dumps(spec,sort_keys=True)
            if k in seen: continue
            seen.add(k); aid=sha_obj({'step':self.step,'slot':len(chosen),'before':len(self.obs),'spec':spec}); chosen.append({'action_id':aid,'proposal_mode':mode,'spec':spec})
        return chosen
    def observe(self,rows): self.obs.extend(copy.deepcopy(rows)); self.step+=1
    def state(self): return {'schema':'model_dream_structure_v23_controller','step':self.step,'observations':self.obs,'rng':self.r.bit_generator.state}

def run(caps: Path, out: Path, segments: int, candidates: int, epochs: int, seed: int, device: str):
    z=np.load(caps,allow_pickle=False); X=z['X_fit'].astype(np.float32); y=z['y_fit'].astype(np.float32); p=z['parent_fit_oof'].astype(np.float32)
    folds=[(z[f'fold_train_{i}'].astype(int),z[f'fold_hold_{i}'].astype(int)) for i in range(3)]
    ctl=DreamController(seed); out.mkdir(parents=True,exist_ok=True); started=time.time(); allrows=[]
    for seg in range(segments):
        acts=ctl.propose(candidates); rows=[]
        for a in acts:
            fold_rows=[]
            for fi,(tr,ho) in enumerate(folds):
                fold_dir=out/f'segment_{seg:02d}'/a['action_id'][:12]/f'fold_{fi:02d}'
                pred,meta=train_one(X[tr],y[tr],p[tr],X[ho],p[ho],a['spec'],seed+seg*1000+len(rows)*17+fi,epochs,device,fold_dir)
                (fold_dir/'MANIFEST.json').write_text(json.dumps({'schema':'model_dream_structure_v23_fold_manifest','segment':seg,'action_id':a['action_id'],'fold':fi,'fit_rows':tr.tolist(),'hold_rows':ho.tolist(),'fit_labels_used':True,'hold_labels_passed_to_train':False,'hold_labels_scored_after_prediction':True,'query_labels_loaded':False,'source_sha256':sha_file(SOURCE),'caps_sha256':sha_file(caps),'spec':a['spec']},ensure_ascii=False,indent=2),encoding='utf-8')
                # scorer is outside the worker; hold labels are never passed into train_one
                gain=(wmape(p[ho],y[ho])-wmape(pred,y[ho])).tolist(); fold_rows.append({'fold':fi,'gain':gain,'candidate_wmape':wmape(pred,y[ho]).tolist(),'parent_wmape':wmape(p[ho],y[ho]).tolist(),'meta':meta})
            g=np.mean([r['gain'] for r in fold_rows],0).tolist(); row={**a,'observed':True,'gain':g,'folds':fold_rows,'feedback_source_round':seg,'observed_at':time.time(),'metric_scope':'sealed_fold_hold'}; rows.append(row); allrows.append(row)
        ctl.observe(rows); (out/f'segment_{seg:02d}.json').write_text(json.dumps({'schema':'model_dream_structure_v23_segment','segment':seg,'actions':rows,'query_labels_loaded':False,'outer_labels_loaded':False},ensure_ascii=False,indent=2),encoding='utf-8'); (out/'CONTROLLER_STATE.json').write_text(json.dumps(ctl.state(),ensure_ascii=False,indent=2),encoding='utf-8')
    best=max(allrows,key=lambda r:float(np.mean(r['gain']))) if allrows else None
    result={'schema':'model_dream_structure_v23_result','status':'COMPLETED_RESEARCH_ONLY','segments':segments,'candidates_per_segment':candidates,'epochs':epochs,'source_sha256':sha_file(SOURCE),'caps_sha256':sha_file(caps),'device':device,'elapsed_seconds':time.time()-started,'best':best,'all_rows':allrows,'all_three_dual_positive':bool(best and np.all(np.asarray(best['gain'])>1e-5)),'candidate_zip_created':False,'official_score':None}
    (out/'RESULT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8'); return result

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--caps',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--segments',type=int,default=4); ap.add_argument('--candidates',type=int,default=4); ap.add_argument('--epochs',type=int,default=60); ap.add_argument('--seed',type=int,default=251005); ap.add_argument('--device',default=''); a=ap.parse_args(); print(json.dumps(run(a.caps,a.out,a.segments,a.candidates,a.epochs,a.seed,a.device),ensure_ascii=False,indent=2))
if __name__=='__main__': main()
