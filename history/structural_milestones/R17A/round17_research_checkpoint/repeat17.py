from env17 import *
from anova17 import AnovaKernel17
from lattice17 import LatticePosterior17
from tensor17 import TensorInteraction17
import argparse,gc
from joblib import Parallel,delayed
PICKS=[('anova',86),('anova',84),('anova',81),('lattice',31),('lattice',30),('lattice',25),('lattice',1),('lattice',34)]

def one(n,s):
 arr={};configs={};base=np.zeros_like(Y)
 for fam,i in PICKS:
  rr=json.loads((ROOT17/f'results/{fam}_3_20261031.json').read_text());configs[f'{fam}{i}']=rr[i]['config'];arr[f'{fam}{i}']=np.zeros_like(Y)
 for k in range(n):
  c=joblib.load(ROOT17/f'cache/{n}_{s}_{k}.joblib');tr,va=c['tr'],c['va'];m=c['model'];base[va]=c['pva'];t=time.time()
  for name,cfg in configs.items():
   if name.startswith('anova'):mod=AnovaKernel17(**cfg).fit(X.iloc[tr],Y[tr],c['ptr'],m.base.time,m.base.iron)
   elif name.startswith('lattice'):mod=LatticePosterior17(**cfg).fit(X.iloc[tr],Y[tr],c['ptr'],m.base.time if cfg['target']=='time' else m.base.iron,CTX)
   arr[name][va]=mod.predict(X.iloc[va])
  print(n,s,k,time.time()-t,flush=True);del c,m;gc.collect()
 rec={key:[dict(step=w,**metrics(Y,base*np.exp(w*d))) for w in [-.5,.25,.5,1,1.5]] for key,d in arr.items()}
 np.savez_compressed(ROOT17/f'results/repeat_{n}_{s}.npz',baseline=base,**arr);(ROOT17/f'results/repeat_{n}_{s}.json').write_text(json.dumps(dict(configs=configs,metrics=rec),indent=2))
 print('COMPLETE',n,s,{key:max(v,key=lambda a:a['score'])['score'] for key,v in rec.items()},flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--jobs',type=int,default=2);a=p.parse_args()
 with threadpool_limits(1):Parallel(n_jobs=a.jobs)(delayed(one)(n,s) for s in SEEDS for n in [3,5])
