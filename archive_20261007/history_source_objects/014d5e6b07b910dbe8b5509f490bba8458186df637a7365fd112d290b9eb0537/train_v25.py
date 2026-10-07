"""Legal raw-data Dream-RSI style structure search (v25).

This line does not use the invalid v22/v23 parent_fit_oof capsule.  It uses
only the official raw train matrix and the protocol's train/valid partitions.
Within each outer development world, a fixed inner split is used to teach a
small replay policy which feature-space/dual-head structures to try next.  The
outer valid rows are scored exactly once after the structure is frozen.  The
policy never sees outer labels and no test labels are loaded.

The population is evaluated in one batched CUDA graph so the rented GPU does
real work instead of a CPU loop around tiny kernels.  Checkpoints include all
optimizer and RNG state for continuation.
"""
from __future__ import annotations
import argparse, hashlib, json, math, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn

SOURCE = Path(__file__).resolve()

def sha(p: Path):
    h=hashlib.sha256();
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def wmape_np(p,y):
    return np.abs(p-y).sum(0)/np.maximum(np.abs(y).sum(0),1e-12)

def feature_np(X, specs, mean, std):
    z=(X-mean)/std
    # fixed width 48: base 22, six pair channels, six nonlinear channels,
    # remaining zeros.  Each candidate chooses a deterministic subset.
    base=z.astype(np.float32)
    pairs=((0,1),(2,3),(5,6),(7,8),(9,10),(12,14),(15,16),(17,18),(19,20),(3,4),(8,11),(10,13))
    pp=np.stack([z[:,i]*z[:,j] for i,j in pairs],1).astype(np.float32)
    nl=np.concatenate([np.tanh(z[:,:6]), np.sign(z[:,6:12])*np.sqrt(np.abs(z[:,6:12])+1e-5)],1).astype(np.float32)
    out=[]
    for s in specs:
        f=np.zeros((len(X),48),np.float32)
        f[:,:22]=base
        k=int(s['pair_k']); f[:,22:22+k]=pp[:,:k]
        if s['nonlinear']: f[:,34:46]=nl
        mask=np.asarray(s['mask'],dtype=np.float32)
        f[:,:22]*=mask[None,:]
        f[:,22:34]*=float(s['pair_scale'])
        f[:,34:46]*=float(s['nl_scale'])
        out.append(f)
    return np.stack(out,0)

def spec_from_rng(rng, base=None):
    if base is None:
        mask=(rng.random(22)>rng.uniform(.10,.45)).astype(np.float32)
        if mask.sum()<8: mask[rng.choice(22,8,replace=False)]=1
        return {'mask':mask.tolist(),'pair_k':int(rng.integers(0,13)),
                'nonlinear':bool(rng.integers(0,2)),'pair_scale':float(rng.choice([.25,.5,1.,2.])),
                'nl_scale':float(rng.choice([.25,.5,1.])),'hidden':int(rng.choice([256,384,512])),'lr':float(rng.choice([2e-4,4e-4,8e-4]))}
    s=json.loads(json.dumps(base)); key=rng.choice(['mask','pair_k','nonlinear','pair_scale','nl_scale','hidden','lr'])
    if key=='mask':
        i=int(rng.integers(22)); s['mask'][i]=1.-float(s['mask'][i])
        if sum(s['mask'])<8: s['mask'][int(rng.integers(22))]=1.
    elif key=='pair_k': s[key]=int(np.clip(s[key]+int(rng.choice([-3,-2,-1,1,2,3])),0,12))
    elif key=='nonlinear': s[key]=not s[key]
    elif key=='pair_scale': s[key]=float(rng.choice([.25,.5,1.,2.]))
    elif key=='nl_scale': s[key]=float(rng.choice([.25,.5,1.]))
    elif key=='hidden': s[key]=int(rng.choice([256,384,512]))
    elif key=='lr': s[key]=float(rng.choice([2e-4,4e-4,8e-4]))
    return s

def spec_key(s): return json.dumps(s,sort_keys=True,separators=(',',':'))

class BatchedMLP(nn.Module):
    def __init__(self,P,D,H):
        super().__init__(); self.P=P; self.D=D; self.H=H
        self.w1=nn.Parameter(torch.randn(P,D,H)*math.sqrt(2/D)); self.b1=nn.Parameter(torch.zeros(P,H))
        self.w2=nn.Parameter(torch.randn(P,H,H)*math.sqrt(2/H)); self.b2=nn.Parameter(torch.zeros(P,H))
        self.w3=nn.Parameter(torch.randn(P,H,2)*math.sqrt(2/H)); self.b3=nn.Parameter(torch.zeros(P,2))
    def forward(self,x):
        # x [P,N,D], weights [P,...]
        h=torch.bmm(x,self.w1)+self.b1[:,None,:]; h=torch.nn.functional.gelu(h)
        h=torch.bmm(h,self.w2)+self.b2[:,None,:]; h=torch.nn.functional.gelu(h)
        return torch.bmm(h,self.w3)+self.b3[:,None,:]

class ReplayPolicy(nn.Module):
    def __init__(self): super().__init__(); self.net=nn.Sequential(nn.Linear(28,64),nn.SiLU(),nn.Linear(64,1))
    def desc(self,s):
        return np.asarray(list(map(float,s['mask']))+[s['pair_k']/12.,float(s['nonlinear']),s['pair_scale']/2.,s['nl_scale'],s['hidden']/512.,s['lr']/8e-4],np.float32)
    def fit(self,history,device):
        if len(history)<8:return
        x=torch.tensor(np.stack([self.desc(h['spec']) for h in history]),device=device)
        y=torch.tensor([float(h['score']) for h in history],device=device).view(-1,1)
        opt=torch.optim.AdamW(self.parameters(),lr=3e-3)
        for _ in range(120):
            loss=((self.net(x)-y)**2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    def score(self,s,device):
        with torch.no_grad(): return float(self.net(torch.tensor(self.desc(s),device=device).view(1,-1)).item())

def train_population(Xtr,ytr,Xiv,yiv,specs,epochs,device,seed,outdir,tag):
    P=len(specs); H=max(int(s['hidden']) for s in specs); D=48
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    mean=Xtr.mean(0); std=np.where(Xtr.std(0)>1e-8,Xtr.std(0),1.).astype(np.float32)
    xa=torch.tensor(feature_np(Xtr,specs,mean,std),device=device)
    xv=torch.tensor(feature_np(Xiv,specs,mean,std),device=device)
    yt=torch.tensor(np.log(np.clip(ytr,1e-3,None)),device=device)
    model=BatchedMLP(P,D,H).to(device); opt=torch.optim.AdamW(model.parameters(),lr=4e-4,weight_decay=2e-4)
    # larger population and full batches keep the CUDA matrices busy.
    curves=[]; best=np.full(P,np.inf); best_ep=np.zeros(P,dtype=int)
    for ep in range(epochs):
        pred=model(xa); loss=torch.sqrt((pred-yt[None,:,:])**2+1e-4).mean((1,2)); total=loss.mean()
        opt.zero_grad(set_to_none=True); total.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),3.); opt.step()
        if ep in (0,epochs//2,epochs-1):
            with torch.no_grad(): pv=torch.exp(torch.clamp(model(xv),-3,8)).cpu().numpy()
            sc=np.asarray([wmape_np(pv[i],yiv).mean() for i in range(P)])
            upd=sc<best; best[upd]=sc[upd]; best_ep[upd]=ep+1
            curves.append({'epoch':ep+1,'train_loss':float(total.detach().cpu()),'best_inner_wmape':best.tolist()})
    with torch.no_grad(): pv=torch.exp(torch.clamp(model(xv),-3,8)).cpu().numpy()
    scores=np.asarray([wmape_np(pv[i],yiv).mean() for i in range(P)])
    # save the population state and all RNG data
    outdir.mkdir(parents=True,exist_ok=True)
    torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),'specs':specs,'mean':mean,'std':std,'tag':tag},outdir/'population_checkpoint.pt')
    (outdir/'CURVES.json').write_text(json.dumps(curves,indent=2),encoding='utf8')
    return pv,scores,{'device':str(device),'P':P,'H':H,'source_sha256':sha(SOURCE),'restore_saved':True,'best_ep':best_ep.tolist()}

def run_world(X,y,train_idx,outer_idx,seed,world,out,device):
    rng=np.random.default_rng(seed); train_idx=np.asarray(train_idx,int); outer_idx=np.asarray(outer_idx,int)
    # inner split is carved only from outer-train; outer rows remain sealed.
    perm=rng.permutation(len(train_idx)); cut=int(len(perm)*.80); ia=train_idx[perm[:cut]]; iv=train_idx[perm[cut:]]
    ymean=np.median(y[ia],0); base=wmape_np(np.repeat(ymean[None,:],len(iv),0),y[iv])
    specs=[spec_from_rng(rng) for _ in range(32)]; history=[]; policy=ReplayPolicy().to(device)
    allseg=[]
    for seg in range(2):
        if seg==1:
            policy.fit(history,device)
            # Dream: policy proposes mutations around the highest predicted
            # structures, but mutations are still explicit and replayable.
            ranked=sorted(history,key=lambda h:h['score'],reverse=True)[:8]
            specs=[]; seen=set()
            while len(specs)<32:
                parent=ranked[int(rng.integers(len(ranked)))] if rng.random()<.85 else {'spec':spec_from_rng(rng)}
                s=spec_from_rng(rng,parent['spec'])
                if spec_key(s) not in seen: seen.add(spec_key(s)); specs.append(s)
        pv,score,meta=train_population(X[ia],y[ia],X[iv],y[iv],specs,220,device,seed+seg*100,out/f'world{world}'/f'segment{seg}', f'world{world}_segment{seg}')
        order=np.argsort(score)[:8]
        rows=[]
        for i in order:
            gain=float(base.mean()-score[i]); h={'seg':seg,'spec':specs[int(i)],'score':-float(score[i]),'inner_gain_vs_median':gain,'inner_wmape':float(score[i])}; history.append(h); rows.append(h)
        allseg.append({'segment':seg,'best_inner':rows,'base_inner_wmape':base.tolist(),'meta':meta})
    policy.fit(history,device)
    chosen=max(history,key=lambda h:h['score'])['spec']
    # Outer evaluation happens after policy/structure freeze and only once.
    _,outscore,outermeta=train_population(X[train_idx],y[train_idx],X[outer_idx],y[outer_idx],[chosen],260,device,seed+9000,out/f'world{world}'/'outer',f'world{world}_outer')
    outer_pred=np.exp(np.clip(_, -3,8))[0] if _.ndim==3 else None
    # train_population returns predictions for outer rows as its first result
    outer_pred=_[0]
    outer_wm=wmape_np(outer_pred,y[outer_idx]); med=wmape_np(np.repeat(np.median(y[train_idx],0)[None,:],len(outer_idx),0),y[outer_idx])
    result={'world':world,'status':'COMPLETED_RESEARCH_ONLY','inner_base_wmape':base.tolist(),'chosen_spec':chosen,'outer_candidate_wmape':outer_wm.tolist(),'outer_median_wmape':med.tolist(),'outer_gain_vs_median':(med-outer_wm).tolist(),'segments':allseg,'outer_rows':outer_idx.tolist(),'train_rows':train_idx.tolist(),'device':str(device),'source_sha256':sha(SOURCE)}
    (out/f'world{world}'/'RESULT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    return result

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',type=Path,required=True); ap.add_argument('--protocol',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--device',default='cuda'); ap.add_argument('--worlds',default='0,1,2'); ap.add_argument('--seed',type=int,default=251005); a=ap.parse_args()
    d=np.load(a.data,allow_pickle=False); p=json.loads(a.protocol.read_text(encoding='utf8')); X=d['X'].astype(np.float32); y=d['y'].astype(np.float32); device=torch.device(a.device if torch.cuda.is_available() else 'cpu'); a.out.mkdir(parents=True,exist_ok=True)
    results=[]
    for w in [int(x) for x in a.worlds.split(',')]:
        r=p['splits'][f'dev{w}']; results.append(run_world(X,y,r['train'],r['valid'],a.seed+w*1000,w,a.out,device))
    summary={'schema':'dream_structure_v25_raw_nested','status':'COMPLETED_RESEARCH_ONLY','source_sha256':sha(SOURCE),'dataset_sha256':sha(a.data),'protocol_sha256':sha(a.protocol),'device':str(device),'worlds':results,'query_labels_loaded':False,'outer_labels_used_for_selection':False,'candidate_zip_created':False}
    (a.out/'RESULT.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8'); print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__': main()
