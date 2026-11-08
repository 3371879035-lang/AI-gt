"""Nested OOF residual gate using model-disagreement features."""
from common8 import *
from round7_model import selected_parts
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,lasso_path
from sklearn.model_selection import KFold

NAMES=['r2','r5','pure_raw','pure_corrected','gate','t0','t4','t_scale','iron_lin','iron_link']
def parts(model,x):
 base=model.predict(x);pp=selected_parts(model.base,x)
 raw=np.concatenate([np.log(pp[name]/base) for name in NAMES],axis=1)
 extra=np.c_[model.skew.predict(x)-model.base.time_scale.predict(x),model.harmonic.predict(x)]
 return base,np.c_[raw,extra]

def inner_one(n,s,k):
 dest=ROOT/'cache'/f'inner_{n}_{s}_{k}.npz'
 if dest.exists():return
 a=cache(n,s,k);tr=a['tr'];q=np.zeros((len(tr),2));dd=np.zeros((len(tr),23))
 for it,iv in KFold(3,shuffle=True,random_state=481).split(tr):
  model=Round7Regressor().fit(X.iloc[tr[it]],Y[tr[it]])
  q[iv],dd[iv]=parts(model,X.iloc[tr[iv]])
 np.savez_compressed(dest,pred=q,disagreement=dd)
 emit(dict(stage='inner_gate_cache',n=n,seed=s,fold=k))

def run(seed=20261031,n=5):
 out={};start=time.time()
 for k in range(n):
  a=cache(n,seed,k);tr,va=a['tr'],a['va'];inn=np.load(ROOT/'cache'/f'inner_{n}_{seed}_{k}.npz');p=inn['pred'];dd=inn['disagreement'];q,dv=parts(a['model'],X.iloc[va])
  sc=StandardScaler().fit(X.iloc[tr]);z=np.clip(sc.transform(X.iloc[tr]),-4,4);v=np.clip(sc.transform(X.iloc[va]),-4,4)
  # Weighted log residuals approximate original-scale prediction error.
  r=(Y[tr]-p)/p
  for mode in ['constant','linear','nonlinear','model']:
   if mode=='constant':g=np.ones((len(tr),1));h=np.ones((len(va),1))
   elif mode=='linear':g=np.c_[np.ones(len(tr)),z];h=np.c_[np.ones(len(va)),v]
   elif mode=='nonlinear':g=np.c_[np.ones(len(tr)),np.tanh(z),np.tanh(z)**2];h=np.c_[np.ones(len(va)),np.tanh(v),np.tanh(v)**2]
   elif mode=='model':g=np.c_[np.ones(len(tr)),np.log(p/p.mean(0)),np.log(p/p.mean(0))**2];h=np.c_[np.ones(len(va)),np.log(q/p.mean(0)),np.log(q/p.mean(0))**2]
   fa=(dd[:,:,None]*g[:,None,:]).reshape(len(tr),-1);fb=(dv[:,:,None]*h[:,None,:]).reshape(len(va),-1)
   # Shared scale for each model difference: don't inflate near-zero target differences.
   scaler=StandardScaler().fit(fa);fa=scaler.transform(fa);fb=scaler.transform(fb)
   for alpha in [100,1000,10000,100000,1000000]:
    model=Ridge(alpha=alpha).fit(fa,r);delta=model.predict(fb)
    for w in [.3,1,2,3]:
     name=f'{mode}_a{alpha}_w{w}'
     if name not in out:out[name]=np.zeros_like(Y)
     out[name][va]=q*(1+w*delta)
  emit(dict(stage='gate_fold',seed=seed,n=n,k=k,seconds=time.time()-start))
 np.savez_compressed(ROOT/'results'/f'gate_{n}_{seed}.npz',**out)
 emit(dict(family='gate',n=n,seed=seed,scores={key:score(p) for key,p in out.items()}),f'gate_{n}_{seed}.json')
if __name__=='__main__':
 Parallel(n_jobs=3)(delayed(inner_one)(5,20261031,k) for k in range(5))
 run()
