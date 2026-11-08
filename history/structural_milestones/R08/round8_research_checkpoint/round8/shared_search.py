from common8 import *
from shared_shape import SharedShape

def run(c,seed=20261031,n=5):
 label='shared_'+'_'.join(str(c[k]) for k in ['target','center_method','tie','anchor','kind','amplitude'])
 dest=ROOT/'results'/f'{label}_{n}_{seed}.npz'
 if dest.exists():return
 delta=np.zeros_like(Y)
 for k in range(n):
  a=cache(n,seed,k);m=a['model'];tr,va=a['tr'],a['va'];target=c['target'];ref=m.base.time_scale if target=='time' else m.base.iron_center
  yt=np.log(Y[tr,1]) if target=='time' else np.log(Y[tr,0])-.38*np.log(Y[tr,1])
  mm=SharedShape(**c).fit(X.iloc[tr],yt,ref);d=mm.predict(X.iloc[va])-ref.predict(X.iloc[va]);delta[va]=np.c_[.38*d,d] if target=='time' else np.c_[d,np.zeros(len(va))]
 base=OLD[f'{n}fold_{seed}_round7'];preds={f'w{w}':base*np.exp(w*delta) for w in [-1,.3,.7,1,1.5,2,3]}
 np.savez_compressed(dest,delta=delta,**preds)
 emit(dict(family='shared',config=c,seed=seed,n=n,scores={key:score(p) for key,p in preds.items()}),f'{label}_{n}_{seed}.json')
if __name__=='__main__':
 configs=[]
 for target in ['time','iron']:
  for method in ['median','harrell','trim0.05','trim0.15','trim0.25','midhinge']:
   for tie in [0,1,5,30]:
    configs.append(dict(target=target,center_method=method,tie=tie,anchor=0,kind='base',amplitude=0))
 for kind in ['base','tanh','tanhall']:
  for anchor in [1,3,10,30]:
   for amplitude in [0,30]:
    configs.append(dict(target='time',center_method='harrell',tie=10,anchor=anchor,kind=kind,amplitude=amplitude))
 Parallel(n_jobs=3)(delayed(run)(c) for c in configs)
