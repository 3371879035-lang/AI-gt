from common8 import *
from pursuit_model import ProjectionCorrection

def run(mode,coordinate,seed=20261031,n=5):
 label=f'pursuit_{mode}_{coordinate}_{n}_{seed}';dest=ROOT/'results'/f'{label}.npz'
 if dest.exists():return
 deltas={};nz=[]
 for k in range(n):
  a=cache(n,seed,k);tr,va=a['tr'],a['va'];r=np.log(Y[tr]/a['pt'])
  m=ProjectionCorrection(mode=mode,coordinate=coordinate).fit(X.iloc[tr],r)
  for alpha,d in m.predict_path(X.iloc[va]).items():
   if alpha not in deltas:deltas[alpha]=np.zeros_like(Y)
   deltas[alpha][va]=d
  nz.append([(alpha,[int(np.count_nonzero(m.paths[j][:,h])) for j in range(2)]) for h,alpha in enumerate(m.alphas)])
  print('pursuit fold',mode,coordinate,k,flush=True)
 base=OLD[f'{n}fold_{seed}_round7'];preds={f'a{al}_w{w}':base*np.exp(w*d) for al,d in deltas.items() for w in [.25,.5,1,2]}
 np.savez_compressed(dest,**preds)
 emit(dict(family='pursuit',mode=mode,coordinate=coordinate,seed=seed,n=n,nonzero=nz,scores={s:score(p) for s,p in preds.items()}),f'{label}.json')
if __name__=='__main__':
 Parallel(n_jobs=2)(delayed(run)(mode,co) for mode in ['pairs','sparse','dense'] for co in ['raw','gaussian'])
