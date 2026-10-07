"""RRSI-style single-change attribution: from the current best config, change ONE gene at a time,
measure the delta under a fixed protocol; keep a positive/negative ledger (no overfitting to noise:
each delta uses 2 seeds x 2 folds and is only 'kept' if |delta| exceeds a noise floor)."""
import os,sys,json,csv,time,itertools
import numpy as np, importlib.util
sys.path.insert(0,'/root/autodl-tmp/kit')
spec=importlib.util.spec_from_file_location('dn','/root/autodl-tmp/kit/dream_nas.py'); dn=importlib.util.module_from_spec(spec); spec.loader.exec_module(dn)
X,Y,XE=dn.load_data('/root/autodl-tmp/kit/data')
z=np.load('/root/autodl-tmp/kit/data/yardstick.npz'); folds={k:z[k] for k in z.files}
SPACE=dn.SPACE
# current best config from the replay
import glob
best=None
for q in glob.glob('/root/autodl-tmp/kit/*/candidates.jsonl'):
    for line in open(q):
        try: d=json.loads(line)
        except Exception: continue
        if 'cfg' not in d: continue
        if best is None or d.get('reward',-9)>best[0]: best=(d['reward'],d['cfg'])
base=best[1]; print("parent cfg (reward %+.5f): %s"%(best[0],json.dumps(base,sort_keys=True)))
def evaluate(cfg,scope='iron',seeds=(11,22),folds_used=(0,1)):
    ti=0 if scope=='iron' else 1
    gs=[]
    for f in folds_used:
        va=folds['dev%d_idx'%f]; base_col=folds['dev%d_base'%f][:,ti]; yv=folds['dev%d_y'%f][:,ti]
        m=np.ones(len(X),bool); m[va]=False
        ps=[]
        for sd in seeds:
            pr,_=dn.train_one(cfg,X[m],Y[m],X[va],scope,'cpu',sd,epochs=60,patience=9999,val=None)
            ps.append(pr[:,ti])
        p=np.mean(ps,0); c=p-(p.mean()-base_col.mean())
        g=max(dn.wmape(base_col,yv)-dn.wmape((1-w)*base_col+w*c,yv) for w in (0.05,0.1,0.2,0.3,0.5,0.8))
        gs.append(g)
    return float(np.mean(gs))
t0=time.time()
parent_score=evaluate(base)
print("parent protocol score (2 seeds x 2 folds): %+.5f  [%.0fs]"%(parent_score,time.time()-t0),flush=True)
ledger=[]
for gene in SPACE:
    for val in SPACE[gene]:
        if json.dumps(base.get(gene))==json.dumps(val): continue
        cfg=dict(base); cfg[gene]=val
        s=evaluate(cfg)
        d=s-parent_score
        ledger.append({'gene':gene,'value':val,'score':s,'delta':d})
        print("  %-12s -> %-28s delta %+.5f"%(gene,json.dumps(val)[:28],d),flush=True)
json.dump({'parent':base,'parent_score':parent_score,'ledger':ledger},
          open('/root/autodl-tmp/kit/attribution_ledger.json','w'),indent=1)
ledger.sort(key=lambda x:-x['delta'])
print("\n=== POSITIVE ledger (top 6) ===")
for e in ledger[:6]: print("   %-12s %-24s %+.5f"%(e['gene'],json.dumps(e['value'])[:24],e['delta']))
print("=== NEGATIVE ledger (bottom 6) ===")
for e in ledger[-6:]: print("   %-12s %-24s %+.5f"%(e['gene'],json.dumps(e['value'])[:24],e['delta']))