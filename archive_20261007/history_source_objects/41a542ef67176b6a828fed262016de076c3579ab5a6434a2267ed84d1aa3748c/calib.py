"""Distribution calibration family: scale/shift/quantile-map our predictions. Untried post-processing."""
import numpy as np, csv, json
from pathlib import Path
D=Path(r'Z:\repro_repo\work\v20y_final_20260926\data')
z=np.load(r'Z:\research\iron_w07_oof.npy')   # incumbent OOF (iron, time)
POS=np.load(r'Z:\research\pool141_dev.npz')  # 141-expert pool dev preds
P40={f:np.stack([np.load(r'Z:\research\poolT_folds\t_%d__%s.npz'%(s,f))['time'] for s in range(500001,500041)]) for f in ('dev0','dev1','dev2')}
FOLDS={f:np.asarray(json.loads((Path('Z:/repro_repo')/s).read_text(encoding='utf-8'))['fold']['valid'])
       for f,s in (('dev0','work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json'),
                   ('dev1','work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json'),
                   ('dev2','work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json'))}
with open(D/'train_samples.csv',encoding='utf-8-sig',newline='') as fh:
    Y=np.array([[float(r['tap_iron']),float(r['tap_time_len'])] for r in csv.DictReader(fh)])
def wm(p,y): return float(np.abs(p-y).sum()/np.abs(y).sum())
# our best time column: median of 181 experts (as in the shipped ticket), level-aligned to incumbent
print("=== TIME: variance/quantile calibration of the 181-expert median blend ===")
for w in (0.30,):
    tot={}
    for f in FOLDS:
        va=FOLDS[f]; inc=z[va,1]; yv=Y[va,1]
        P=np.vstack([POS[f],P40[f]]); med=np.median(P,0)
        base=(1-w)*inc+w*med if False else inc
        p=med-(med.mean()-inc.mean()); p=(1-w)*inc+w*p
        alphas=np.arange(0.8,1.61,0.05)
        best=None
        for a in alphas:
            q=p.mean()+a*(p-p.mean())
            g=wm(inc,yv)-wm(q,yv)
            if best is None or g>best[1]: best=(a,g)
        print("  fold %s: incumbent %.5f | our blend %.5f | best alpha %.2f -> %.5f (gain %+.5f)"%(
            f,wm(inc,yv),wm(p,yv),best[0],wm(p.mean()+best[0]*(p-p.mean()),yv),best[1]))
        tot[f]=best
    print("  per-fold best alpha:",{k:v[0] for k,v in tot.items()})
print()
print("=== IRON: same test on the incumbent iron column (is IT under-dispersed?) ===")
for f in FOLDS:
    va=FOLDS[f]; inc=z[va,0]; yv=Y[va,0]
    best=None
    for a in np.arange(0.7,1.61,0.05):
        q=inc.mean()+a*(inc-inc.mean())
        g=wm(inc,yv)-wm(q,yv)
        if best is None or g>best[1]: best=(a,g)
    print("  fold %s: incumbent iron %.5f | best alpha %.2f -> %.5f (gain %+.5f)"%(f,wm(inc,yv),best[0],
          wm(inc.mean()+best[0]*(inc-inc.mean()),yv),best[1]))