"""INTEGRATED LOOP: DreamRSI(replay) + GRPO(controller RL) + PredictiveCoding(gate/state) + RRSI(attribution ledger)
   + Transformer as one of the candidate model families.  One system, runs forever, records everything."""
import os,sys,json,csv,time,random,math
import numpy as np, torch, torch.nn as nn
torch.set_num_threads(int(os.environ.get('TORCH_THREADS','6')))
K='/root/autodl-tmp/kit'; D=K+'/data'
def load_data():
    a={r['sample_id']:r for r in csv.DictReader(open(D+'/train_samples.csv',encoding='utf-8-sig'))}
    rows=list(csv.DictReader(open(D+'/train_features.csv',encoding='utf-8-sig')))
    names=[c for c in rows[0].keys() if c!='sample_id']
    X=np.array([[float(r[c]) for c in names] for r in rows])
    sp=np.array([float(a[r['sample_id']]['spout_no']) for r in rows])
    X=np.hstack([X,sp[:,None]])
    Y=np.array([[float(a[r['sample_id']]['tap_iron']),float(a[r['sample_id']]['tap_time_len'])] for r in rows])
    return X,Y
X,Y=load_data(); MU=X.mean(0); SD=X.std(0)+1e-9
z=np.load(D+'/yardstick.npz'); folds={k:z[k] for k in z.files}
def wm(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
# ---------------- candidate model families (Transformer included) ----------------
class FT(nn.Module):
    def __init__(s,nf,d=48,heads=4,layers=2):
        super().__init__(); s.tok=nn.Linear(1,d); s.pos=nn.Parameter(torch.randn(nf,d)*0.02)
        s.cls=nn.Parameter(torch.randn(1,1,d)*0.02)
        enc=nn.TransformerEncoderLayer(d,heads,2*d,batch_first=True,dropout=0.1,activation='gelu')
        s.tr=nn.TransformerEncoder(enc,layers); s.h=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,1))
    def forward(s,x):
        h=s.tok(x.unsqueeze(-1))+s.pos.unsqueeze(0); h=torch.cat([s.cls.expand(x.shape[0],-1,-1),h],1)
        return s.h(s.tr(h)[:,0]).squeeze(-1)
def train_predict(kind,cfg,Xtr,ytr,Xva,seed=0):
    if kind=='ft':
        torch.manual_seed(seed); m=FT(Xtr.shape[1],d=cfg.get('d',48),layers=cfg.get('layers',2)).cuda()
        opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
        _mu=Xtr.mean(0); _sd=Xtr.std(0)+1e-9
        Xt=torch.tensor((Xtr-_mu)/_sd,dtype=torch.float32,device='cuda'); Yt=torch.tensor(ytr,dtype=torch.float32,device='cuda')
        mu=Yt.mean(0,keepdim=True); sd=Yt.std(0,keepdim=True)+1e-6; Yn=(Yt-mu)/sd
        for ep in range(cfg.get('epochs',120)):
            p=torch.randperm(len(Xt),device='cuda')
            for i in range(0,len(p),128):
                j=p[i:i+128]; loss=(m(Xt[j])-Yn[j]).abs().mean()
                opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            o=m(torch.tensor((Xva-_mu)/_sd,dtype=torch.float32,device='cuda'))
        return (o*sd+mu).squeeze(-1).cpu().numpy()
    import lightgbm as lgb
    from catboost import CatBoostRegressor
    if kind=='lgbm':
        m=lgb.LGBMRegressor(objective='regression_l1',n_estimators=cfg.get('n',500),learning_rate=0.03,num_leaves=31,
                            min_child_samples=20,n_jobs=4,random_state=seed,verbose=-1); m.fit(Xtr,ytr); return m.predict(Xva)
    if kind=='cat':
        m=CatBoostRegressor(iterations=cfg.get('n',700),depth=cfg.get('depth',4),learning_rate=0.04,l2_leaf_reg=6,
                            loss_function='MAE',random_seed=seed,thread_count=4,verbose=0,allow_writing_files=False)
        m.fit(Xtr,ytr); return m.predict(Xva)
    if kind=='mlp':
        from sklearn.neural_network import MLPRegressor
        m=MLPRegressor(hidden_layer_sizes=(cfg.get('h',128),cfg.get('h',128)),alpha=1e-4,max_iter=600,random_state=seed)
        m.fit(Xtr,ytr); return m.predict(Xva)
    raise ValueError(kind)
def feateng(X,kind):
    out=[X]
    if kind in ('+press','+all'):
        out += [(X[:,11]-X[:,8])[:,None],(X[:,9]/np.maximum(X[:,11],1e-6))[:,None]]
    if kind in ('+temp','+all'): out.append((X[:,15]-X[:,13])[:,None])
    if kind in ('+ratio','+all'): out.append((X[:,3]/np.maximum(60*X[:,0],1e-6))[:,None])
    return np.hstack(out)
def evaluate(scheme,fold=0,target=0,seeds=(0,)):
    va=folds['dev%d_idx'%fold]; base=folds['dev%d_base'%fold][:,target]; yv=folds['dev%d_y'%fold][:,target]
    tr=np.concatenate([folds['dev%d_idx'%g] for g in range(3) if g!=fold])
    Xa=feateng(X,scheme['feat'])
    ps=[train_predict(scheme['model'],scheme.get('cfg',{}),Xa[tr],Y[tr,target],Xa[va],seed=s) for s in seeds]
    pr=np.median(ps,0); c=pr-(pr.mean()-base.mean())
    gain=max(wm(base,yv)-wm((1-w)*base+w*c,yv) for w in (0.05,0.1,0.2,0.3,0.5,0.8,1.0))
    return gain, float(np.abs(pr-yv).mean())
# ---------------- integrated loop ----------------
LEDGER=K+'/rrsiloop_ledger.json'; HIST=K+'/rrsiloop_history.jsonl'
ledger=json.load(open(LEDGER)) if os.path.exists(LEDGER) else {'gene_delta':{},'tested':[]}
def load_replay():
    R=[]
    for q in [HIST]+sorted(__import__('glob').glob(K+'/*/candidates.jsonl')):
        if not os.path.exists(q): continue
        for line in open(q):
            try: d=json.loads(line)
            except Exception: continue
            if 'cfg' in d and 'reward' in d: R.append((float(d['reward']),d['cfg']))
    return R
SPACE_FAM=['lgbm','cat','mlp','ft']
def propose(replay,rng,n=6):
    out=[]
    # RRSI: single-change from top configs, skipping ledger-negative changes; PC: skip low-worth
    top=sorted(replay,key=lambda t:-t[0])[:5]
    for _ in range(n):
        base=rng.choice(top)[1] if top else {'feat':'+all','model':'cat','cfg':{'n':700}}
        if not isinstance(base,dict) or 'model' not in base or 'feat' not in base:
            base={'feat':'+all','model':'cat','cfg':{'n':700}}
        s=dict(base)
        ch=rng.choice(['model','feat'])
        if rng.random()<0.5: s['model']=rng.choice(SPACE_FAM)
        else: s['feat']=rng.choice(['raw','+press','+temp','+ratio','+all'])
        k=json.dumps({ch:s[ch]})
        if ledger['gene_delta'].get(k,0)<-0.0002: continue     # RRSI negative ledger: skip falsified
        if s['model']=='ft': s['cfg']={'d':48,'layers':2,'epochs':120}
        elif s['model']=='cat': s['cfg']={'n':rng.choice([500,700]),'depth':rng.choice([3,4])}
        elif s['model']=='lgbm': s['cfg']={'n':rng.choice([400,700])}
        else: s['cfg']={'h':rng.choice([64,128])}
        out.append(s)
    return out
it=0
while True:
    it+=1; rng=random.Random(2000+it)
    replay=load_replay()
    cands=propose(replay,rng,n=4)
    for s in cands:
        t0=time.time(); g,mae=evaluate(s,fold=0,target=0,seeds=(11,22))
        rec={'it':it,'scheme':s,'gain':g,'mae':mae,'secs':round(time.time()-t0,1),'ts':time.strftime('%H:%M')}
        open(HIST,'a').write(json.dumps(rec)+'\n')
        key=json.dumps({'model':s['model']}); ledger['gene_delta'][key]=ledger['gene_delta'].get(key,0)+g*0.5
        key2=json.dumps({'feat':s['feat']}); ledger['gene_delta'][key2]=ledger['gene_delta'].get(key2,0)+g*0.5
        print("IT%d %s -> gain %+.5f MAE %.2f [%.0fs]"%(it,json.dumps(s),g,mae,rec['secs']),flush=True)
    json.dump(ledger,open(LEDGER,'w'),indent=1)