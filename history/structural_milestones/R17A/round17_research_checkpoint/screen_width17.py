from env17 import *
from width17 import WidthPosterior17
from joblib import Parallel,delayed
CONFIGS=[dict(shared_sd=a,pair_sd=b) for a in [0,.05,.15,None] for b in [0,.1,.3,None]]
def run(n,s):
 with threadpool_limits(1):
  out={f'c{i}':np.zeros_like(Y) for i in range(len(CONFIGS))};p=np.zeros_like(Y)
  for k in range(n):
   c=joblib.load(ROOT17/f'cache/{n}_{s}_{k}.joblib');tr,va=c['tr'],c['va'];base=c['model'];p[va]=c['pva']
   m=WidthPosterior17().setup(X.iloc[tr],Y[tr],c['ptr'],base.base.time,CTX)
   PL=np.column_stack([mm.predict_log(X.iloc[va]) for mm in m.models]);ref=base.base.time.predict(X.iloc[va])
   for i,cfg in enumerate(CONFIGS):
    for key,val in cfg.items():setattr(m,key,val)
    m.set_weights();d=PL@m.weights-ref;out[f'c{i}'][va]=np.c_[.38*d,d]
  np.savez_compressed(ROOT17/f'results/width_{n}_{s}.npz',baseline=p,**out);print('DONE',n,s,flush=True)
if __name__=='__main__':
 (ROOT17/'results/width_configs.json').write_text(json.dumps(CONFIGS,indent=2));Parallel(n_jobs=3)(delayed(run)(n,s) for n in [3,5] for s in SEEDS)
