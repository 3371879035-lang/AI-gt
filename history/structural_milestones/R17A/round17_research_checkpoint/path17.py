"""Replay the actual trained model graph without refitting or fabricated scores."""
from env17 import *
from round7_model import selected_parts

def paths(model,X):
 r15=model.base;r14=r15.base;r12=r14.r12;r9=r12.base;r8=r9.base;r7=r8.base;r6=r7.base
 p16=model.predict(X);refi=np.log(p16[:,0])-.38*np.log(p16[:,1]);reft=np.log(p16[:,1])
 parts={}
 for key,ob in [('r6',r6),('r7',r7),('r8',r8),('r9',r9),('r12',r12),('r14',r14),('r15',r15)]:parts[key]=np.log(ob.predict(X)/p16)
 parts['r13']=np.log(r14.gen13.predict(X,r14.latent13)/p16)
 for key,pr in selected_parts(r6,X).items():parts['old_'+key]=np.log(pr/p16)
 for key,ref in [('time_scale',r6.time_scale),('time_amplitude',r6.time_amplitude),('time_ref',r6.reference_time),('time_shared',r15.shared),('time_gen12',r12.gen),('time_center',r15.center.alternative),('time_gen13',r14.gen13.time)]:
  dt=ref.predict(X)-reft;parts[key]=np.c_[.38*dt,dt]
 for key,ref in [('iron_center',r6.iron_center),('iron_reference',r6.reference_iron)]:
  di=ref.predict(X)-refi;parts[key]=np.c_[di,np.zeros(len(di))]
 for key,delta in zip(['delta15_rotation','delta15_kernel','delta15_shared'],r15.deltas(X)):parts[key]=delta
 for key,delta in model.deltas(X).items():parts['delta16_'+key]=delta
 parts['delta12_latent']=r12.latent.predict(X);parts['delta12_pair']=r12.pair.predict(X)
 for i,(entry,ob) in enumerate(r14.corrections):
  if entry['family']=='residual':delta=ob.predict(X)
  else:
   target=entry['config']['target'];v=ob.predict(X)-r12.base.reference(target).predict(X);delta=np.c_[.38*v,v] if target=='time' else np.c_[v,np.zeros(len(v))]
  parts['delta14_'+str(i)]=delta
 return parts

if __name__=='__main__':
 with threadpool_limits(1):
  for s in SEEDS:
   for n in [3,5]:
    dest=ROOT17/f'results/paths_{n}_{s}.npz'
    if dest.exists():continue
    arr={};p=np.zeros_like(Y)
    for k in range(n):
     c=joblib.load(ROOT17/f'cache/{n}_{s}_{k}.joblib');tr,va=c['tr'],c['va'];d=paths(c['model'],X.iloc[va]);p[va]=c['pva']
     for key,v in d.items():
      if key not in arr:arr[key]=np.zeros_like(Y)
      arr[key][va]=v
    np.savez_compressed(dest,baseline=p,**arr);print(n,s,'done',len(arr),flush=True)
