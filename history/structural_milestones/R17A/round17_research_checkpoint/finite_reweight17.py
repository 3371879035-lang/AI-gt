from env17 import *
from scipy.optimize import minimize

def main():
 zz=[]
 for n in [3,5]:
  for s in SEEDS:
   z=dict(np.load(ROOT17/f'results/paths_{n}_{s}.npz'));r=dict(np.load(ROOT17/f'results/repeat_{n}_{s}.npz'));z.update({k:r[k] for k in ['lattice31','anova86']});zz.append((n,s,z))
 out=[]
 for target in [0,1]:
  names=[k for k in zz[0][2] if k!='baseline'];base=np.concatenate([z['baseline'][:,target] for _,_,z in zz]);truth=np.tile(Y[:,target],len(zz));sc=truth.mean()
  A=np.column_stack([np.concatenate([z['baseline'][:,target]*np.expm1(z[k][:,target]) for _,_,z in zz])/sc for k in names]);r=(truth-base)/sc
  keep=[]
  for j in range(len(names)):
   if np.linalg.norm(A[:,j])<1e-8:continue
   if any(np.max(abs(A[:,j]-A[:,k]))<1e-10 for k in keep):continue
   keep.append(j)
  A=A[:,keep];names=[names[k] for k in keep];pen=np.mean(abs(A),0)
  for lam in [0,.05,.15]:
   def fun(w):
    res=A@w-r;sr=np.sqrt(res*res+1e-8);sw=np.sqrt(w*w+1e-6);return 1000*(sr.mean()+lam*(pen*sw).sum()),1000*(A.T@(res/sr)/len(r)+lam*pen*w/sw)
   fit=minimize(fun,np.zeros(A.shape[1]),jac=True,method='L-BFGS-B',bounds=[(-1,1)]*A.shape[1],options={'maxiter':1500,'ftol':1e-13,'gtol':1e-9})
   w=fit.x;pred=base+sc*(A@w);scores=[]
   for j,(n,s,z) in enumerate(zz):
    p=z['baseline'].copy();p[:,target]=pred[j*len(Y):(j+1)*len(Y)];scores.append(dict(folds=n,seed=s,score=pooled_score(p)))
   rec=dict(target=target,penalty=lam,success=bool(fit.success),mean3=float(np.mean([r['score'] for r in scores if r['folds']==3])),mean5=float(np.mean([r['score'] for r in scores if r['folds']==5])),weights={k:float(v) for k,v in zip(names,w) if abs(v)>.02},full_weights={k:float(v) for k,v in zip(names,w)},partitions=scores,scope='optimistic smooth finite-span fit on development labels; not independent validation, no bound certificate')
   out.append(rec);print(json.dumps(rec),flush=True)
 (ROOT17/'results/finite_reweight.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
 with threadpool_limits(1):main()
