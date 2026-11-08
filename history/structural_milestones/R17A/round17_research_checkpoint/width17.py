"""Training-fitted finite shared-width posterior for the existing time response.
Widths share calculation and are selected/averaged from training likelihood only.
This is a local empirical-Bayes approximation, not a noise-limit certificate.
"""
import numpy as np
from scipy.special import logsumexp
from lattice17 import LatticePosterior17

class FixedWidth17(LatticePosterior17):
 def __init__(self,shared=1.2,pair=1.8):
  super().__init__(target='time',shape='lattice',grid=.005,spread=0,offset=True);self.shared=shared;self.pair=pair
 def design(self,X):
  self.widths=np.array([self.shared,self.shared,1.,self.shared,self.pair]);return super().design(X)

class WidthPosterior17:
 def __init__(self,shared_sd=.05,pair_sd=.1):self.shared_sd=shared_sd;self.pair_sd=pair_sd
 def setup(self,X,y,pred,reference,context):
  self.models=[];self.coords=[];self.loglik=[]
  for a in np.linspace(1.05,1.35,7):
   for b in np.linspace(1.5,2.1,7):
    m=FixedWidth17(float(a),float(b)).fit(X,y,pred,reference,context)
    # Gaussian profiled likelihood with the shape design's volume correction.
    A=m.design(X)[:,1:];A=A-A.mean(0);G=A.T@A
    loss=(len(X)-A.shape[1])*m.noise+(m.coef-m.mu)@G@(m.coef-m.mu)
    self.loglik.append(-.5*len(X)*np.log(loss/len(X))-.5*np.linalg.slogdet(G)[1]);self.coords.append([a,b]);self.models.append(m)
  self.coords=np.array(self.coords);self.loglik=np.array(self.loglik);return self
 def set_weights(self):
  z=self.loglik.copy()
  for j,(sd,c) in enumerate([(self.shared_sd,1.2),(self.pair_sd,1.8)]):
   if sd==0:z[np.abs(self.coords[:,j]-c)>1e-6]=-np.inf
   elif sd is not None:z-=.5*((self.coords[:,j]-c)/sd)**2
  self.weights=np.exp(z-logsumexp(z));return self
 def fit(self,X,y,pred,reference,context):return self.setup(X,y,pred,reference,context).set_weights()
 def predict_log(self,X):return np.column_stack([m.predict_log(X) for m in self.models])@self.weights
 def predict(self,X):
  d=self.predict_log(X)-self.models[0].ref.predict(X);return np.c_[.38*d,d]
