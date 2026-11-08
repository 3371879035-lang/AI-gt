from env17 import *
from tied17 import *
from joblib import Parallel,delayed
import gc
CONFIGS=[dict(shape=sh,grid=g,spread=sd,spoutfactor=sf,offset=True) for sh in ['native','lattice'] for g,sd,sf in [(0,0,1),(.0025,0,1),(.0025,0,2),(.005,0,1),(.005,0,2),(.005,.25,1),(.005,.25,2),(.01,0,1),(.01,.25,1)]]
def one(n,s):
 dest=ROOT17/f'results/tied_{n}_{s}.npz';arr={f'c{i}':np.zeros_like(Y) for i in range(len(CONFIGS))};base=np.zeros_like(Y)
 for k in range(n):
  c=joblib.load(ROOT17/f'cache/{n}_{s}_{k}.joblib');tr,va=c['tr'],c['va'];m=c['model'];base[va]=c['pva']
  for i,cfg in enumerate(CONFIGS):
   mm=TiedLattice17(**cfg).fit(X.iloc[tr],Y[tr],c['ptr'],m.base.time,CTX);arr[f'c{i}'][va]=mm.predict(X.iloc[va])
  del m,c;gc.collect()
 np.savez_compressed(dest,baseline=base,**arr);dest.with_suffix('.json').write_text(json.dumps(CONFIGS,indent=2));print('DONE',n,s,flush=True)
if __name__=='__main__':
 with threadpool_limits(1):Parallel(n_jobs=3)(delayed(one)(n,s) for n in [3,5] for s in SEEDS)
