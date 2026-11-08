from env18 import *
from compact18 import CompactCurve18
from anchor18 import AnchoredCurve18
from jointcurve18 import JointShared18
from joblib import Parallel,delayed
import argparse,itertools

def configs():
 c=[]
 # Bounded, documented model families, not per-row weighting.
 for target in ['time','iron']:
  groups=['pressure3','both','free'] if target=='time' else ['free','oxygen_consumption','pig_fuel2']
  for group,center,grid in itertools.product(groups,[0.,.5],[0.,.005,.01]):c.append(dict(target=target,center_mix=center,group=group,grid=grid,temperature=2.,offset=0.,width='local'))
  for group,offset in itertools.product(groups,[.5,1.]):c.append(dict(target=target,center_mix=.5,group=group,grid=.005,temperature=2.,offset=offset,width='local'))
 return c

def fold(n,s,k,cs):
 c=load_cache(n,s,k);tr=c['tr'];va=c['va'];out=[];tt=time.time()
 with threadpool_limits(1):
  for j,cf in enumerate(cs):
   kw=cf.copy(); fam=kw.pop('family','compact');cls={'anchor':AnchoredCurve18,'joint':JointShared18,'compact':CompactCurve18}[fam]
   m=cls(**kw).fit(X.iloc[tr],Y[tr],c['ptr'],c[cf['target']],CTX);out.append(m.predict(X.iloc[va]))
 print('DONE',n,s,k,'seconds',time.time()-tt,flush=True);return va,c['pva'],np.array(out)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=[20261031]);p.add_argument('--folds',nargs='+',type=int,default=[3,5]);p.add_argument('--config-file');p.add_argument('--name',default='compact');a=p.parse_args();cs=json.loads(Path(a.config_file).read_text()) if a.config_file else configs()
 (ROOT18/f'results/{a.name}_configs.json').write_text(json.dumps(cs,indent=2))
 for n in a.folds:
  for s in a.seeds:
   r=Parallel(n_jobs=2)(delayed(fold)(n,s,k,cs) for k in range(n));base=np.zeros_like(Y);ds=np.zeros((len(cs),len(Y),2))
   for v,b,d in r:base[v]=b;ds[:,v]=d
   np.savez_compressed(ROOT18/f'results/{a.name}_{n}_{s}.npz',baseline=base,deltas=ds,actual=Y)
   scores=[]
   for j,cf in enumerate(cs):
    for step in [.5,1.,1.5]:
     pp=base*np.exp(step*ds[j]);score=metrics(Y,pp)['score'];scores.append(dict(j=j,step=step,score=score,gain=score-metrics(Y,base)['score'],config=cf))
   scores.sort(key=lambda d:d['score'],reverse=True)
   (ROOT18/f'results/{a.name}_{n}_{s}.json').write_text(json.dumps(scores,indent=2));print('TOP',n,s,json.dumps(scores[:12]),flush=True)
