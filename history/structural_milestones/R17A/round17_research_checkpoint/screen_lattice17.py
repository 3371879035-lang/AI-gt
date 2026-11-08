from env17 import *
from lattice17 import *
import argparse,gc

def run(n,s):
 configs=[dict(target=t,shape=sh,grid=g,spread=sd,offset=o) for t in ['time','iron'] for sh in ['native','context','lattice'] for o in [False,True] for g,sd in [(0,0),(.005,0),(.01,0),(.01,.25),(.01,.5),(.02,.25)]]
 arr={f'c{i}':np.zeros_like(Y) for i in range(len(configs))};base=np.zeros_like(Y);diagnostics=[]
 for k in range(n):
  c=joblib.load(ROOT17/f'cache/{n}_{s}_{k}.joblib');tr,va=c['tr'],c['va'];m=c['model'];base[va]=c['pva'];t=time.time()
  for i,cfg in enumerate(configs):
   ref=m.base.time if cfg['target']=='time' else m.base.iron
   mm=LatticePosterior17(**cfg).fit(X.iloc[tr],Y[tr],c['ptr'],ref,CTX);arr[f'c{i}'][va]=mm.predict(X.iloc[va]);diagnostics.append(dict(fold=k,index=i,**mm.diagnostics))
  print('fold',n,s,k,time.time()-t,flush=True);del c,m;gc.collect()
 rec=[]
 for i,cfg in enumerate(configs):
  rr=[dict(step=w,**metrics(Y,base*np.exp(w*arr[f'c{i}']))) for w in [-.5,.25,.5,1]];rec.append(dict(index=i,config=cfg,results=rr,best=max(rr,key=lambda a:a['score'])))
 print('BEST',[(r['index'],r['config'],r['best']['step'],r['best']['score']) for r in sorted(rec,key=lambda r:-r['best']['score'])[:8]],flush=True)
 np.savez_compressed(ROOT17/f'results/lattice_{n}_{s}.npz',baseline=base,**arr);(ROOT17/f'results/lattice_{n}_{s}.json').write_text(json.dumps(rec,indent=2));(ROOT17/f'results/lattice_{n}_{s}_diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--folds',type=int,default=3);p.add_argument('--seed',type=int,default=20261031);a=p.parse_args()
 with threadpool_limits(1):run(a.folds,a.seed)
