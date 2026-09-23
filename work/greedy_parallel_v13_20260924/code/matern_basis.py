from __future__ import annotations
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

class Matern32JointBasis:
    def __init__(self,gamma=.35,centers=13,alpha=.3):
        self.gamma=float(gamma);self.centers=int(centers);self.alpha=float(alpha)
    def _kernel(self,x,c):
        d=np.abs(x[:,None]-c[None,:]);r=np.sqrt(3*self.gamma)*d
        return (1+r)*np.exp(-r)
    def _design_fit(self,X):
        X=self.scaler.fit_transform(np.asarray(X,float));qs=np.linspace(.05,.95,self.centers);self.centers_=[];blocks=[]
        for j in range(X.shape[1]):
            c=np.quantile(X[:,j],qs);self.centers_.append(c);blocks.append(self._kernel(X[:,j],c))
        return np.concatenate(blocks,axis=1)
    def _design(self,X):
        X=self.scaler.transform(np.asarray(X,float))
        return np.concatenate([self._kernel(X[:,j],self.centers_[j]) for j in range(X.shape[1])],axis=1)
    def fit(self,X,y):
        self.scaler=StandardScaler();P=self._design_fit(X);self.model=Ridge(alpha=self.alpha).fit(P,np.asarray(y,float));return self
    def predict(self,X):return self.model.predict(self._design(X))

def combine_v13(v10,joint_log,c=.35,weight=.5):
    v10=np.asarray(v10,float);q=np.asarray(joint_log,float)
    if v10.ndim!=2 or v10.shape[1]!=2 or q.shape!=v10.shape:raise ValueError('shape mismatch')
    raw=np.exp(q[:,0]-c*q[:,1]+c*np.log(v10[:,1]))
    out=v10.copy();out[:,0]=(1-weight)*v10[:,0]+weight*raw
    if not np.isfinite(out).all() or (out<=0).any():raise ValueError('invalid prediction')
    return out
