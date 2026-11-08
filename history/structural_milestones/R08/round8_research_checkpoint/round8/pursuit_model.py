"""Sparse projection-pursuit residuals selected entirely inside each fit fold."""
import numpy as np
from sklearn.preprocessing import StandardScaler,QuantileTransformer
from sklearn.linear_model import lasso_path, Ridge

class ProjectionCorrection:
 def __init__(self,mode='sparse',alpha=.002,n_atoms=12288,coordinate='raw',max_active=512,output_basis='innovations'):
  self.mode=mode;self.alpha=alpha;self.n_atoms=n_atoms;self.coordinate=coordinate;self.max_active=max_active;self.output_basis=output_basis
 def inputs(self,X,fit=False):
  ar=np.asarray(X,dtype=float)
  if fit:
   if self.coordinate=='gaussian': self.transform=QuantileTransformer(n_quantiles=min(300,len(ar)),output_distribution='normal',random_state=123).fit(ar)
   else:self.transform=StandardScaler().fit(ar)
  return np.clip(self.transform.transform(ar),-5,5).astype(np.float32)
 def make_atoms(self,d):
  rng=np.random.default_rng(1731)
  w=np.zeros((d,self.n_atoms),dtype=np.float32)
  for k in range(self.n_atoms):
   count=2 if self.mode=='pairs' else (int(rng.choice([2,3,4,d])) if self.mode=='sparse' else d)
   j=rng.choice(d,count,replace=False);v=rng.normal(size=count);v/=np.linalg.norm(v)
   w[j,k]=v
  self.W=w;self.scale=np.exp(rng.uniform(np.log(.25),np.log(16),self.n_atoms)).astype(np.float32)
  self.shift=rng.uniform(-np.pi,np.pi,self.n_atoms).astype(np.float32)
  self.kind=np.arange(self.n_atoms)%3
 def atoms(self,z,indices=None):
  idx=np.arange(self.n_atoms) if indices is None else np.asarray(indices)
  q=z@self.W[:,idx];q*=self.scale[idx];q+=self.shift[idx]
  kinds=self.kind[idx]
  q[:,kinds==0]=np.sin(q[:,kinds==0]);q[:,kinds==1]=np.tanh(q[:,kinds==1]);q[:,kinds==2]=np.exp(-.5*q[:,kinds==2]**2)
  return q
 def fit(self,X,residual):
  z=self.inputs(X,True);self.make_atoms(z.shape[1]);a=self.atoms(z)
  mu=a.mean(0);sd=np.maximum(a.std(0),.01);a=(a-mu)/sd
  y=np.asarray(residual).copy()
  if self.output_basis=='innovations':y[:,0]-=.38*y[:,1]
  self.mean_y=y.mean(0);yc=y-self.mean_y
  cor=np.abs(a.T@yc)/len(y)
  indices=np.unique(np.concatenate([np.argpartition(cor[:,j],-self.max_active)[-self.max_active:] for j in range(2)]))
  self.indices=indices;self.mu=mu[indices];self.sd=sd[indices];a=np.asfortranarray(a[:,indices],dtype=float)
  self.paths={};self.alphas=[.004,.003,.002,.0015,.001,.0005]
  for j in range(2):
   aa,cs,duals=lasso_path(a,yc[:,j],alphas=self.alphas,max_iter=2000,tol=1e-4)
   self.paths[j]=cs
  self.coef=np.column_stack([self.paths[j][:,self.alphas.index(self.alpha)] for j in range(2)])
  return self
 def predict_path(self,X):
  a=(self.atoms(self.inputs(X),self.indices)-self.mu)/self.sd
  result={}
  for k,alpha in enumerate(self.alphas):
   d=np.column_stack([a@self.paths[j][:,k] for j in range(2)])+self.mean_y
   if self.output_basis=='innovations': d[:,0]+=.38*d[:,1]
   result[alpha]=d
  return result
 def predict(self,X):return self.predict_path(X)[self.alpha]
