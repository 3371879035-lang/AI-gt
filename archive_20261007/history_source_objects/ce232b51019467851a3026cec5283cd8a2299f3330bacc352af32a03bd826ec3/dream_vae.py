"""The model DREAMS new structures:
  (1) train a VAE over config encodings of the high-reward history
  (2) sample random latents -> decode -> nearest valid config = a NEW structure the model invented
  (3) score the inventions with the learned reward predictor + uncertainty
  (4) emit top inventions as real experiments (seedcfgs) -> execute -> history -> repeat"""
import json,glob,os
import numpy as np, torch, torch.nn as nn
torch.set_num_threads(int(os.environ.get('TORCH_THREADS','8')))
K='/root/autodl-tmp/kit'
rows=[]
for q in glob.glob(K+'/*/candidates.jsonl'):
    for line in open(q):
        try: d=json.loads(line)
        except Exception: continue
        if 'cfg' in d and 'reward' in d: rows.append((float(d['reward']),d['cfg']))
for q in glob.glob(K+'/*/dream_nas_log.json'):
    try: d=json.load(open(q))
    except Exception: continue
    for e in d.get('log',[]):
        if e.get('best_reward') is not None: rows.append((float(e['best_reward']),e['best']['cfg']))
print("history:",len(rows),"configs (mean reward %.5f)"%np.mean([r for r,_ in rows]))
genes=sorted({k for _,c in rows for k in c})
vals={k:sorted({json.dumps(c.get(k)) for _,c in rows}) for k in genes}
def encode(c):
    v=[]
    for k in genes:
        o=[0.0]*len(vals[k]); t=json.dumps(c.get(k))
        if t in vals[k]: o[vals[k].index(t)]=1.0
        v+=o
    return np.array(v,dtype=np.float32)
E=np.stack([encode(c) for _,c in rows]); R=np.array([r for r,_ in rows])
# weight training toward high-reward configs (dream about what works)
w=np.exp((R-R.max())/0.01); w/=w.sum()
class VAE(nn.Module):
    def __init__(s,d,zd=12):
        super().__init__()
        s.e1=nn.Linear(d,64); s.e2=nn.Linear(64,32); s.mu=nn.Linear(32,zd); s.lv=nn.Linear(32,zd)
        s.d1=nn.Linear(zd,32); s.d2=nn.Linear(32,64); s.d3=nn.Linear(64,d)
    def enc(s,x):
        h=torch.relu(s.e1(x)); h=torch.relu(s.e2(h)); return s.mu(h),s.lv(h)
    def dec(s,z):
        h=torch.relu(s.d1(z)); h=torch.relu(s.d2(h)); return torch.sigmoid(s.d3(h))
    def forward(s,x):
        mu,lv=s.enc(x); z=mu+torch.randn_like(mu)*torch.exp(0.5*lv); return s.dec(z),mu,lv
d=E.shape[1]; m=VAE(d).cuda(); opt=torch.optim.AdamW(m.parameters(),lr=2e-3,weight_decay=1e-5)
Et=torch.tensor(E,device='cuda'); Wt=torch.tensor(w,dtype=torch.float32,device='cuda')
for ep in range(3000):
    out,mu,lv=m(Et)
    rec=((out-Et)**2).mean(1)
    loss=(Wt*rec).sum()+1e-3*((-0.5*(1+lv-mu**2-lv.exp())).mean())
    opt.zero_grad(); loss.backward(); opt.step()
print("VAE trained (recon %.4f)"%float(loss))
# ---- dream: sample latents, decode, snap to nearest valid gene values, dedupe
rng=np.random.default_rng(0); dreams=[]; seen=set()
with torch.no_grad():
    for batch in range(40):
        z=torch.randn(256,12,device='cuda')
        dec=m.dec(z).cpu().numpy()
        for row in dec:
            cfg={}; p=0; ok=True
            for k in genes:
                seg=row[p:p+len(vals[k])]; p+=len(vals[k])
                cfg[k]=json.loads(vals[k][int(np.argmax(seg))])
            t=json.dumps(cfg,sort_keys=True)
            if t in seen: continue
            seen.add(t); dreams.append(cfg)
print("dreamed %d novel structures"%len(dreams))
# ---- score dreams with the reward predictor (reuse LightGBM on the same encoding + state)
import lightgbm as lgb
gbest=R.max(); f_best=gbest; f_trend=0.0; f_n=40
def feat(c,unc=False):
    v=[f_best,f_trend,f_n/80.0,gbest,0.5]
    return np.concatenate([v,encode(c).astype(float)])
Xd=np.stack([feat(c) for c in dreams]); Xh=np.stack([feat(c) for _,c in rows])
mems=[lgb.LGBMRegressor(n_estimators=250,learning_rate=0.05,num_leaves=15,min_child_samples=10,subsample=0.8,
      subsample_freq=1,colsample_bytree=0.8,n_jobs=8,random_state=sd,verbose=-1).fit(Xh,R) for sd in range(5)]
P=np.stack([mm.predict(Xd) for mm in mems]); mu=P.mean(0); sd_=P.std(0)
worth=mu+1.0*sd_
top=np.argsort(-worth)[:12]
out=[]
for i in top:
    out.append({'cfg':dreams[i],'pred':float(mu[i]),'unc':float(sd_[i]),'worth':float(worth[i])})
    open(K+'/dream_worker_%d.seedcfg'%len(out),'w').write(json.dumps(dreams[i]))
json.dump({'dreams':out},open(K+'/dream_proposals.json','w'),indent=1)
print("\nTOP-6 DREAMED structures (model-invented, scored by predictor+uncertainty):")
for o in out[:6]:
    print("  worth %+.5f (pred %+.5f + unc %.5f) %s"%(o['worth'],o['pred'],o['unc'],json.dumps(o['cfg'],sort_keys=True)[:120]))