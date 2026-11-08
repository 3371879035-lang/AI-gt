from common8 import *
from warped_model import WarpedShape

def run(config,seed=20261031,n=5):
 label='warp_'+ '_'.join(str(config[k]) for k in ['target','warp','strength','center_reg','scale_prior','weight'])
 dest=ROOT/'results'/f'{label}_{n}_{seed}.npz'
 if dest.exists():return
 delta=np.zeros_like(Y);fit_errors=[]
 for k in range(n):
  a=cache(n,seed,k);m=a['model'];tr,va=a['tr'],a['va'];t=config['target'];ref=m.base.time_scale if t=='time' else m.base.iron_center
  yt=np.log(Y[tr,1]) if t=='time' else np.log(Y[tr,0])-.38*np.log(Y[tr,1])
  fitted=WarpedShape(**config).fit(X.iloc[tr],yt,ref,weights=Y[tr,1 if t=='time' else 0])
  dv=fitted.predict(X.iloc[va])-ref.predict(X.iloc[va]);delta[va]=np.c_[.38*dv,dv] if t=='time' else np.c_[dv,np.zeros(len(va))]
  fit_errors.append(float(np.std(fitted.predict(X.iloc[tr])-yt)))
 base=OLD[f'{n}fold_{seed}_round7'];preds={f'step_{w}':base*np.exp(w*delta) for w in [-1,.3,.7,1,1.5,2]}
 np.savez_compressed(dest,delta=delta,**preds)
 scores={s:score(p) for s,p in preds.items()}
 emit(dict(family='warp',config=config,seed=seed,n=n,train_stds=fit_errors,scores=scores),f'{label}_{n}_{seed}.json')
if __name__=='__main__':
 jobs=[]
 for target in ['time','iron']:
  for warp in ['sum2','sum3','sum4','link2','saturation','gate','all2','self2']:
   for strength in [1,5,20]:
    jobs.append(dict(target=target,warp=warp,strength=strength,center_reg=3 if target=='time' else 30,scale_prior=3 if target=='time' else 0,weight=0))
 Parallel(n_jobs=3)(delayed(run)(c) for c in jobs)
