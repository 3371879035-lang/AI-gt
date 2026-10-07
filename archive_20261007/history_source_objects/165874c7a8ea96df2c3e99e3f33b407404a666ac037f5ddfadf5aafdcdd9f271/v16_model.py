from __future__ import annotations
import numpy as np
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.linear_model import Ridge
from scipy.linalg import block_diag, solve
from core import UC

TIME_COLS=['total_press_diff','upper_press_diff','lower_press_diff','furnace_throat_temp','hot_air_temp','coal_rate','all_quality','air_press_ratio','spout_no','coke_rate']
TIME_PAIRS=[('coal_rate','all_quality'),('lower_press_diff','coke_rate'),('upper_press_diff','coke_rate')]

class IMQJointBasis:
    def __init__(self,gamma=.5,centers=13,alpha=.3,qlo=.04,qhi=.96):
        self.gamma=gamma;self.centers=centers;self.alpha=alpha;self.qlo=qlo;self.qhi=qhi
    def _k(self,x,c):
        d=x[:,None]-c[None,:];return 1/np.sqrt(1+self.gamma*d*d)
    def _design(self,D,fit=False):
        X=D[UC].to_numpy(float)
        if fit:self.sc=StandardScaler().fit(X)
        X=self.sc.transform(X)
        if fit:
            qs=np.linspace(self.qlo,self.qhi,self.centers)
            self.cs=[np.quantile(X[:,j],qs) for j in range(X.shape[1])]
        blocks=[self._k(X[:,j],self.cs[j]) for j in range(X.shape[1])]
        a=UC.index('fuel_rate');b=UC.index('all_quality')
        pair=(blocks[a][:,:,None]*blocks[b][:,None,:]).reshape(len(X),-1)
        return np.concatenate(blocks+[pair],1)
    def fit(self,D,y):self.model=Ridge(alpha=self.alpha).fit(self._design(D,True),np.asarray(y,float));return self
    def predict(self,D):return self.model.predict(self._design(D))

class PSplineTime:
    def __init__(self,centers=17,alpha=10.,pair_alpha=1.):self.centers=centers;self.alpha=alpha;self.pair_alpha=pair_alpha
    @staticmethod
    def rough(n):
        if n<3:return np.zeros((n,n))
        D=np.diff(np.eye(n),n=2,axis=0);return D.T@D
    def _design(self,D,fit=False):
        X=D[TIME_COLS].to_numpy(float)
        if fit:self.sc=StandardScaler().fit(X);self.sp=[]
        X=self.sc.transform(X);blocks=[];pen=[]
        for j in range(X.shape[1]):
            if fit:self.sp.append(None if len(np.unique(X[:,j]))<=2 else SplineTransformer(n_knots=self.centers,degree=3,include_bias=True,knots='quantile').fit(X[:,[j]]))
            s=self.sp[j];B=X[:,[j]] if s is None else s.transform(X[:,[j]])
            blocks.append(B);pen.append(self.alpha*self.rough(B.shape[1]))
        extra=[]
        for an,bn in TIME_PAIRS:
            a=TIME_COLS.index(an);b=TIME_COLS.index(bn);A=blocks[a];B=blocks[b]
            extra.append((A[:,:,None]*B[:,None,:]).reshape(len(X),-1))
            pen.append(self.pair_alpha*(np.kron(self.rough(A.shape[1]),np.eye(B.shape[1]))+np.kron(np.eye(A.shape[1]),self.rough(B.shape[1]))))
        P=np.concatenate(blocks+extra,1)
        if fit:self.pen=block_diag(*pen)+1e-6*np.eye(P.shape[1]);self.mean=P.mean(0)
        return P-self.mean
    def fit(self,D,y):
        P=self._design(D,True);y=np.asarray(y,float);self.ymean=float(y.mean());self.coef=solve(P.T@P+self.pen,P.T@(y-self.ymean),assume_a='pos',check_finite=False);return self
    def predict(self,D):return self.ymean+self._design(D)@self.coef

def fit_extra(D):
    joint=np.c_[np.log(D.tap_iron.to_numpy(float)),np.log(D.tap_time_len.to_numpy(float))]
    return {'v15':IMQJointBasis().fit(D,joint),'v16_time':PSplineTime().fit(D,np.log(D.tap_time_len.to_numpy(float)))}

def apply(v10,D,extra):
    q=extra['v15'].predict(D)
    raw15=np.exp(q[:,0]-.35*q[:,1]+.35*np.log(v10[:,1]))
    v15=np.c_[.5*v10[:,0]+.5*raw15,v10[:,1]]
    raw_t=np.exp(extra['v16_time'].predict(D));new_t=.65*v15[:,1]+.35*raw_t
    latent=(v15[:,0]-.5*v10[:,0])/.5
    prop=.5*v10[:,0]+.5*latent*(new_t/v15[:,1])**1.5
    out=np.c_[.5*v15[:,0]+.5*prop,new_t]
    if not np.isfinite(out).all() or (out<=0).any():raise ValueError('invalid V16')
    return out
