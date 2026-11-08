from setup16 import *
from transport16 import ResponseTransport
from lowrank16 import LowRankInteraction
from threadpoolctl import threadpool_limits
from joblib import Parallel,delayed

def one(n,s):
 cases=[joblib.load(ROOT16/f'cache/{n}_{s}_{k}.joblib') for k in range(n)];arr={};rows=[]
 for fam,ids in [('transport',[0,16,4]),('lowrank',[26])]:
  source=json.loads((ROOT16/f'results/{fam}_3_20261031.json').read_text())
  for idx in ids:
   cfg=source[idx]['config'];d=np.zeros_like(Y)
   for c in cases:
    tr,va=c['tr'],c['va'];cls=ResponseTransport if fam=='transport' else LowRankInteraction;m=cls(**cfg).fit(X.iloc[tr],Y[tr],c['ptr'],c['time'],c['iron']);d[va]=m.predict(X.iloc[va])
   arr[f'{fam}{idx}']=d;rows.append(dict(family=fam,index=idx,config=cfg,results=[dict(step=w,**metrics(Y,P15[f'{n}fold_{s}_candidate']*np.exp(w*d))) for w in [-1,-.5,-.25,.25,.5,1]]))
 np.savez_compressed(ROOT16/f'results/extra_{n}_{s}.npz',**arr);(ROOT16/f'results/extra_{n}_{s}.json').write_text(json.dumps(rows,indent=2));print(n,s,[(r['family'],r['index'],max(r['results'],key=lambda a:a['score'])['score']) for r in rows],flush=True)
if __name__=='__main__':
 with threadpool_limits(1):Parallel(n_jobs=3)(delayed(one)(n,s) for n in [3,5] for s in SEEDS)
