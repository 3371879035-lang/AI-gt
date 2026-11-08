from env17 import *
from additive17 import *
from joblib import Parallel,delayed
import gc
PICKS=[57,68,69,71]
def one(n,s):
 cfgall=json.loads((ROOT17/'results/additive_3_20261031.json').read_text());arr={f'additive{i}':np.zeros_like(Y) for i in PICKS};base=np.zeros_like(Y)
 for k in range(n):
  c=joblib.load(ROOT17/f'cache/{n}_{s}_{k}.joblib');tr,va=c['tr'],c['va'];m=c['model'];p8=m.base.base.r12.base.base.predict(X.iloc[tr]);base[va]=c['pva']
  for i in PICKS:
   mm=AdditiveCorrection17(**cfgall[i]['config']).fit(X.iloc[tr],Y[tr],c['ptr'],m.base.time,m.base.iron,c['inner'],p8);arr[f'additive{i}'][va]=mm.predict(X.iloc[va])
 np.savez_compressed(ROOT17/f'results/repeat_additive_{n}_{s}.npz',baseline=base,**arr);print('DONE',n,s,flush=True)
if __name__=='__main__':
 with threadpool_limits(1):Parallel(n_jobs=2)(delayed(one)(n,s) for n in [3,5] for s in SEEDS)
