from common8 import *
from conditional_shape import ConditionalShape

def run(c,s=20261031,n=5):
 label='conditional_'+'_'.join(str(c[k]) for k in ['target','gate','strength','kind']);dest=ROOT/'results'/f'{label}_{n}_{s}.npz'
 if dest.exists():return
 delta=np.zeros_like(Y)
 for k in range(n):
  a=cache(n,s,k);tr,va=a['tr'],a['va'];b=a['model'].base;t=c['target'];ref=b.time_scale if t=='time' else b.iron_center;yt=np.log(Y[tr,1]) if t=='time' else np.log(Y[tr,0])-.38*np.log(Y[tr,1]);m=ConditionalShape(**c).fit(X.iloc[tr],yt,ref);d=m.predict(X.iloc[va])-ref.predict(X.iloc[va]);delta[va]=np.c_[.38*d,d] if t=='time' else np.c_[d,np.zeros(len(va))]
 base=OLD[f'{n}fold_{s}_round7'];preds={f'w{w}':base*np.exp(w*delta) for w in [-2,-1,-.5,.3,.7,1,2,3]};np.savez_compressed(dest,delta=delta,**preds);emit(dict(family='conditional',config=c,seed=s,n=n,scores={k:score(p) for k,p in preds.items()}),f'{label}_{n}_{s}.json')
if __name__=='__main__':
 configs=[dict(target=t,gate=g,strength=a,kind=k) for t in ['iron','time'] for g in ['spout'] for a in [.1,.3,1,3,10] for k in ['shape','joint']]
 Parallel(n_jobs=3)(delayed(run)(c) for c in configs)
