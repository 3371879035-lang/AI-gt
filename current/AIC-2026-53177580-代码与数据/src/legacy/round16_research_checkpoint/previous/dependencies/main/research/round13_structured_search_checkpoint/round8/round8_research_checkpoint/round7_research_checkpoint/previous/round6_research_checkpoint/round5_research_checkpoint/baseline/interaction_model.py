"""Low parameter time interaction fitted only on supplied training rows."""
import numpy as np
from scipy.optimize import least_squares
from sklearn.preprocessing import StandardScaler,SplineTransformer
T=['spout_no','hot_air_temp','total_press_diff','air_press_ratio','furnace_throat_temp']
class Shape:
 def __init__(self,kind):self.kind=kind
 def pair(self,z,p):
  u,v=z.T
  if self.kind=='rawproduct': return (u*v)[:,None]
  if self.kind in ['tanhproduct','sinproduct']:
   q=np.exp(p[0])*(u-p[1])*(v-p[2])+p[3];return (np.tanh(q) if self.kind=='tanhproduct' else np.sin(q))[:,None]
  if self.kind=='tanhbilinear':return np.tanh(p[0]*u+p[1]*v+p[2]*u*v+p[3])[:,None]
  return (np.tanh(np.exp(p[0])*(u-p[1]))*np.tanh(np.exp(p[2])*(v-p[3])))[:,None]
 def fit(self,X,t):
  self.sc=StandardScaler().fit(X[T]);zz=self.sc.transform(X[T]);self.spl=SplineTransformer(n_knots=8,include_bias=False,extrapolation='linear').fit(zz);self.pc=StandardScaler().fit(X[['coal_rate','all_quality']]);z=self.pc.transform(X[['coal_rate','all_quality']]);raw=np.column_stack([zz,self.spl.transform(zz)]);self.ds=StandardScaler().fit(raw);d=np.column_stack([np.ones(len(X)),self.ds.transform(raw)])
  def design(p):return np.column_stack([d,self.pair(z,p)])
  def solve(p):
   a=design(p);r=np.full(a.shape[1],10.);r[0]=0;r[-1]=.05;return np.linalg.solve(a.T@a+np.diag(r),a.T@t)
  def fun(p):
   a=design(p);c=solve(p);return np.r_[a@c-t,np.sqrt(10)*c[1:-1],np.sqrt(.05)*c[-1],.003*p]
  p=np.array([.2,.2,.5,0.]) if self.kind=='tanhbilinear' else np.zeros(4)
  self.p=least_squares(fun,p,bounds=(-3,3),max_nfev=120,ftol=1e-7,xtol=1e-7,diff_step=1e-3).x if self.kind!='rawproduct' else p
  self.c=solve(self.p);return self
 def predict(self,X):
  zz=self.sc.transform(X[T]);d=self.ds.transform(np.column_stack([zz,self.spl.transform(zz)]));return np.exp(np.column_stack([np.ones(len(X)),d,self.pair(self.pc.transform(X[['coal_rate','all_quality']]),self.p)])@self.c)
