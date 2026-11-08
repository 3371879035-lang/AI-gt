from common8 import *
def one(n,s,k,tr,va):
 with threadpool_limits(limits=1):
  dest=ROOT/'cache'/f'{n}_{s}_{k}.joblib'
  if dest.exists(): return
  start=time.time();m=Round7Regressor().fit(X.iloc[tr],Y[tr]);a=m.predict(X.iloc[tr]);b=m.predict(X.iloc[va])
  joblib.dump(dict(model=m,tr=tr,va=va,pt=a,pv=b),dest,compress=3)
  emit(dict(n=n,seed=s,k=k,seconds=time.time()-start,diff=float(abs(b-OLD[f'{n}fold_{s}_round7'][va]).max())))
if __name__=='__main__':
 Parallel(n_jobs=3)(delayed(one)(n,s,k,tr,va) for n in [5,3] for s in SEEDS for k,(tr,va) in enumerate(folds(s,n)))
