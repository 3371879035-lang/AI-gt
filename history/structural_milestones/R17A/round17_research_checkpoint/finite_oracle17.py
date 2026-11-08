"""Explicitly optimistic, development-label finite-span diagnosis.
These solver scores are NOT independent validation scores, nor global ceilings.
"""
from env17 import *
from scipy.optimize import linprog
from scipy.sparse import csr_matrix,eye,hstack,vstack

def main():
 zs=[]
 for n in [3,5]:
  for s in SEEDS:
   z=dict(np.load(ROOT17/f'results/paths_{n}_{s}.npz'));e=dict(np.load(ROOT17/f'results/repeat_{n}_{s}.npz'));z.update({k:e[k] for k in ['lattice31','anova86']});zs.append((n,s,z))
 rec=[]
 for target in [0,1]:
  names=[k for k in zs[0][2] if k!='baseline'];B=np.r_[tuple(z['baseline'][:,target] for _,_,z in zs)];YY=np.tile(Y[:,target],len(zs));sc=YY.mean()
  A=np.column_stack([np.r_[tuple(z['baseline'][:,target]*np.expm1(z[k][:,target]) for _,_,z in zs)]/sc for k in names]);b=(YY-B)/sc
  keep=[]
  for j in range(len(names)):
   if np.linalg.norm(A[:,j])<1e-8:continue
   if any(np.max(abs(A[:,j]-A[:,k]))<1e-10 for k in keep):continue
   keep.append(j)
  A=A[:,keep];names=[names[k] for k in keep];N,M=A.shape
  E=eye(N,format='csr');Z=csr_matrix((N,M));I=eye(M,format='csr');ZE=csr_matrix((M,N))
  C=vstack([hstack([csr_matrix(A),-E,Z]),hstack([-csr_matrix(A),-E,Z]),hstack([I,ZE,-I]),hstack([-I,ZE,-I])],format='csr');rhs=np.r_[b,-b,np.zeros(2*M)]
  for lam in [0,.05,.15]:
   t=time.time();objective=np.r_[np.zeros(M),np.ones(N),lam*N*np.mean(abs(A),0)]
   opt=linprog(objective,A_ub=C,b_ub=rhs,bounds=[(-1,1)]*M+[(0,None)]*(N+M),method='highs',options={'time_limit':45})
   if opt.x is None:print('FAILED',target,lam,opt.message,flush=True);continue
   w=opt.x[:M];P=B+sc*(A@w);rr=[]
   for j,(n,s,z) in enumerate(zs):
    q=z['baseline'].copy();q[:,target]=P[j*len(Y):(j+1)*len(Y)];rr.append(dict(folds=n,seed=s,score=pooled_score(q)))
   result=dict(target=target,penalty=lam,success=bool(opt.success),seconds=time.time()-t,weights={k:float(v) for k,v in zip(names,w) if abs(v)>1e-5},mean3=float(np.mean([v['score'] for v in rr if v['folds']==3])),mean5=float(np.mean([v['score'] for v in rr if v['folds']==5])),partitions=rr,scope='optimistic finite-span development-label fit; not independent validation or noise floor')
   rec.append(result);print(json.dumps(result),flush=True)
 (ROOT17/'results/finite_oracle.json').write_text(json.dumps(rec,indent=2))
if __name__=='__main__':
 with threadpool_limits(1):main()
