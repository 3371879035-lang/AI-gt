"""Factorized versus product-only interaction, and physically coupled pressures."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from scipy.special import erf
class PairGeometry:
 def __init__(self,mode='saddle',alpha=100.):self.mode=mode;self.alpha=alpha
 def basis(self,X,fit=False):
  cols=['coal_rate','all_quality','total_press_diff','upper_press_diff','lower_press_diff','hot_air_temp','furnace_throat_temp','furnace_top_temp_avg','air_volume','oxygen','fuel_rate','coke_rate']
  a=X[cols].to_numpy()
  if fit:self.loc=np.median(a,0);self.sd=np.std(a,0)
  z=(a-self.loc)/self.sd;u,v=z[:,0],z[:,1];q=1.8*u*v;t=np.tanh(q)
  if self.mode=='saddle':
   A=np.c_[t*np.tanh(u),t*np.tanh(v),t*(np.tanh(u)**2+np.tanh(v)**2),t*(np.tanh(u)**2-np.tanh(v)**2),t*t]
  elif self.mode=='separable':
   A=np.column_stack([np.tanh(s*u)*np.tanh(s*v)-t for s in [.5,.8,1.2,1.8,2.5]]+[erf(u)*erf(v)-t])
  elif self.mode=='radial':
   A=np.column_stack([np.tanh(q/(1+s*(u*u+v*v)))-t for s in [.05,.2,.5,1,2]]+[np.tanh(q)/np.sqrt(1+s*(u*u+v*v))-t for s in [.2,1]])
  elif self.mode=='pressure':
   p=np.tanh(z[:,2]);b=np.tanh(z[:,3]-z[:,4]);h=np.tanh(z[:,5]);A=np.c_[b,p*b,p*p*b,p*b*b,h*b,h*p*b]
  elif self.mode=='thermal':
   a,b,c=np.tanh(z[:,5:8]).T;A=np.c_[a*b,a*c,b*c,a*b*c,a*a*b,b*b*c]
  else:
   a,b,c,d=np.tanh(z[:,8:12]).T;A=np.c_[a*b,a*c,a*d,b*c,b*d,c*d,a*b*c,a*c*d]
  if fit:self.sc=StandardScaler().fit(A)
  return self.sc.transform(A)
 def fit(self,X,y,p):
  A=self.basis(X,True);r=np.log(y/p);r[:,0]-=.38*r[:,1]
  self.reg=Ridge(alpha=self.alpha).fit(A,r);return self
 def predict(self,X):
  r=self.reg.predict(self.basis(X));r[:,0]+=.38*r[:,1];return r
