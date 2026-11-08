"""One sparse periodic residual component per response, selected inside fit."""
import numpy as np
from scipy.signal import find_peaks
from scipy.optimize import minimize_scalar
from sklearn.preprocessing import StandardScaler
from baseline_model import FEATURES
class HarmonicCorrection:
 def __init__(self,alpha=100):self.alpha=alpha
 def fit(self,X,residual):
  self.cols=FEATURES[1:];self.scaler=StandardScaler().fit(X[self.cols]);a=self.scaler.transform(X[self.cols]);r=np.asarray(residual).copy();r[:,0]-=.38*r[:,1];self.mean=r.mean(0);r-=self.mean
  freqs=np.r_[np.arange(.05,5,.05),np.arange(5,50,.1),np.arange(50,200,.25)];peaks=[[],[]]
  for j in range(len(self.cols)):
   q=a[:,j,None]*freqs[None,:];sn=np.sin(q);cs=np.cos(q);sn-=sn.mean(0);cs-=cs.mean(0)
   ss=(sn*sn).sum(0)+1e-8;cc=(cs*cs).sum(0)+1e-8;sc=(sn*cs).sum(0);u=sn.T@r;v=cs.T@r;det=ss*cc-sc*sc+1e-8
   gain=(cc[:,None]*u*u+ss[:,None]*v*v-2*sc[:,None]*u*v)/det[:,None]
   for t in range(2):
    pp=find_peaks(gain[:,t])[0];best=pp[np.argsort(gain[pp,t])[-4:]]
    for fi in best:peaks[t].append((gain[fi,t],j,fi))
  self.models=[]
  for t in range(2):
   gain,j,fi=sorted(peaks[t],reverse=True)[0]
   def raw(f):return np.c_[np.sin(a[:,j]*f),np.cos(a[:,j]*f)]
   def loss(f):
    aa=raw(f);aa-=aa.mean(0);c=np.linalg.solve(aa.T@aa+1e-7*np.eye(2),aa.T@r[:,t]);return -float(c@(aa.T@r[:,t]))
   opt=minimize_scalar(loss,bounds=(freqs[fi-1],freqs[fi+1]),method='bounded',options={'xatol':1e-5});aa=raw(opt.x);mu=aa.mean(0);aa-=mu;c=np.linalg.solve(aa.T@aa+self.alpha*np.eye(2),aa.T@r[:,t]);self.models.append((j,float(opt.x),mu,c))
  return self
 def predict(self,X):
  z=self.scaler.transform(X[self.cols]);d=np.zeros((len(X),2))
  for t,(j,f,mu,c) in enumerate(self.models):d[:,t]=(np.c_[np.sin(z[:,j]*f),np.cos(z[:,j]*f)]-mu)@c+self.mean[t]
  d[:,0]+=.38*d[:,1];return d
