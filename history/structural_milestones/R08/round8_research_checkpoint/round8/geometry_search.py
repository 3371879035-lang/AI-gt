"""Nonlinear input geometry and response-contribution geometry residual kernels."""
from common8 import *
from sklearn.manifold import Isomap
from sklearn.preprocessing import StandardScaler,QuantileTransformer
from scipy.spatial.distance import cdist
from scipy.linalg import eigh

def curve_coords(X,m):
 blocks=[]
 for model in [m.base.time_scale,m.base.iron_center]:
  z=model.coords(X);sp=(X.spout_no.values==2).astype(float);a=model.design(z,sp,model.p)[0];blocks.append(a[:,2:]*model.c[2:])
 return np.column_stack(blocks+[(X.spout_no.to_numpy()==2).astype(float)])

def run(mode,neighbors=32,dim=5,seed=20261031,n=5):
 tag=f'geometry_{mode}_{neighbors}_{dim}_{n}_{seed}';dest=ROOT/'results'/f'{tag}.npz'
 if dest.exists():return
 out={};t=time.time()
 for k in range(n):
  a=cache(n,seed,k);tr,va=a['tr'],a['va'];m=a['model'];rr=np.log(Y[tr]/a['pt']);rr[:,0]-=.38*rr[:,1];mu=rr.mean(0);rr-=mu
  if mode=='curve':
   z=curve_coords(X.iloc[tr],m);v=curve_coords(X.iloc[va],m);sc=StandardScaler().fit(z);z=sc.transform(z);v=sc.transform(v)
  else:
   transformer=StandardScaler() if mode=='raw' else QuantileTransformer(n_quantiles=300,output_distribution='normal',random_state=42)
   z=transformer.fit_transform(X.iloc[tr,1:]);v=transformer.transform(X.iloc[va,1:]);man=Isomap(n_neighbors=neighbors,n_components=dim,n_jobs=1);z=man.fit_transform(z);v=man.transform(v);sc=StandardScaler().fit(z);z=sc.transform(z);v=sc.transform(v)
  dd=cdist(z,z,'sqeuclidean')/z.shape[1];dv=cdist(v,z,'sqeuclidean')/z.shape[1]
  for le in [.3,.7,1.5,3.]:
   for kernel in ['rbf','matern']:
    r=np.sqrt(dd)/le;rv=np.sqrt(dv)/le
    if kernel=='rbf':kt=np.exp(-.5*r*r);kv=np.exp(-.5*rv*rv)
    else:kt=(1+np.sqrt(3)*r)*np.exp(-np.sqrt(3)*r);kv=(1+np.sqrt(3)*rv)*np.exp(-np.sqrt(3)*rv)
    vals,V=eigh(kt,check_finite=False);vr=V.T@rr;vv=kv@V
    for al in [.1,1,10,100,1000]:
     d=vv@(vr/(np.maximum(vals,0)+al)[:,None])+mu;d[:,0]+=.38*d[:,1]
     for w in [-1,.3,1,2]:
      name=f'{kernel}_l{le}_a{al}_w{w}'
      if name not in out:out[name]=np.zeros_like(Y)
      out[name][va]=a['pv']*np.exp(w*d)
  emit(dict(geometry=mode,neighbors=neighbors,dim=dim,fold=k,seconds=time.time()-t))
 np.savez_compressed(dest,**out);scores={name:score(p) for name,p in out.items()};emit(dict(family='geometry',config=dict(mode=mode,neighbors=neighbors,dim=dim),seed=seed,n=n,scores=scores,seconds=time.time()-t),f'{tag}.json')
if __name__=='__main__':
 configs=[('curve',0,0)]+[(mode,nn,dim) for mode in ['raw','gaussian'] for nn in [16,64] for dim in [3,8]]
 Parallel(n_jobs=3)(delayed(run)(*c) for c in configs)
