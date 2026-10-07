"""Exact two historical geometry classes only; no full pipeline/data reader import.
Local source AST copied read-only from verified cloud archive. See SOURCE_RECEIPT.json.
"""
import numpy as np
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.linear_model import Ridge
from scipy.linalg import block_diag, solve
UC=['air_volume','oxygen','pig','total_press_diff','consumption','fuel_rate','furnace_throat_temp','hot_air_temp','all_quality','lower_press_diff','coal_rate','air_press_ratio','spout_no']
V16_TIME_COLS=['total_press_diff','upper_press_diff','lower_press_diff','furnace_throat_temp','hot_air_temp','coal_rate','all_quality','air_press_ratio','spout_no','coke_rate']
V16_TIME_PAIRS=[('coal_rate','all_quality'),('lower_press_diff','coke_rate'),('upper_press_diff','coke_rate')]
class IMQJointBasis:
    """Exact V15 IMQ joint basis. Important: centers span 4%-96% quantiles."""
    def __init__(self,gamma=.5,centers=13,alpha=.3,qlo=.04,qhi=.96,pair=('fuel_rate','all_quality')):
        self.gamma=float(gamma); self.centers=int(centers); self.alpha=float(alpha)
        self.qlo=float(qlo); self.qhi=float(qhi); self.pair=tuple(pair)
    def _kernel(self,x,c):
        d=x[:,None]-c[None,:]
        return 1/np.sqrt(1+self.gamma*d*d)
    def _design(self,D,fit=False):
        X=D[UC].to_numpy(float)
        if fit:self.scaler=StandardScaler().fit(X)
        X=self.scaler.transform(X)
        if fit:
            qs=np.linspace(self.qlo,self.qhi,self.centers)
            self.centers_=[np.quantile(X[:,j],qs) for j in range(X.shape[1])]
        blocks=[self._kernel(X[:,j],self.centers_[j]) for j in range(X.shape[1])]
        a=UC.index(self.pair[0]); b=UC.index(self.pair[1])
        extra=(blocks[a][:,:,None]*blocks[b][:,None,:]).reshape(len(X),-1)
        return np.concatenate(blocks+[extra],axis=1)
    def fit(self,D,y_joint_log):
        P=self._design(D,True)
        self.model=Ridge(alpha=self.alpha).fit(P,np.asarray(y_joint_log,float))
        return self
    def predict(self,D):
        return self.model.predict(self._design(D,False))

class PSplineTime:
    """V16 pressure-decomposed Time P-spline."""
    def __init__(self,centers=17,alpha=10.,pair_alpha=1.):
        self.centers=int(centers); self.alpha=float(alpha); self.pair_alpha=float(pair_alpha)
    @staticmethod
    def _roughness(n):
        D=np.diff(np.eye(n),n=2,axis=0)
        return D.T@D if n>=3 else np.zeros((n,n))
    def _design(self,D,fit=False):
        X=D[V16_TIME_COLS].to_numpy(float)
        if fit:
            self.scaler=StandardScaler().fit(X); self.transforms=[]
        X=self.scaler.transform(X)
        blocks=[]; penalties=[]
        for j in range(X.shape[1]):
            if fit:
                sp=None if len(np.unique(X[:,j]))<=2 else SplineTransformer(n_knots=self.centers,degree=3,include_bias=True,knots='quantile').fit(X[:,[j]])
                self.transforms.append(sp)
            sp=self.transforms[j]
            b=X[:,[j]] if sp is None else sp.transform(X[:,[j]])
            blocks.append(b); penalties.append(self.alpha*self._roughness(b.shape[1]))
        extras=[]
        for an,bn in V16_TIME_PAIRS:
            a=V16_TIME_COLS.index(an); b=V16_TIME_COLS.index(bn)
            A=blocks[a]; B=blocks[b]
            extras.append((A[:,:,None]*B[:,None,:]).reshape(len(X),-1))
            na=A.shape[1]; nb=B.shape[1]
            penalties.append(self.pair_alpha*(np.kron(self._roughness(na),np.eye(nb))+np.kron(np.eye(na),self._roughness(nb))))
        P=np.concatenate(blocks+extras,axis=1)
        if fit:
            self.penalty_=block_diag(*penalties)+1e-6*np.eye(P.shape[1]); self.pmean=P.mean(axis=0)
        return P-self.pmean
    def fit(self,D,log_time):
        P=self._design(D,True); y=np.asarray(log_time,float); self.ymean=float(y.mean())
        self.coef=solve(P.T@P+self.penalty_,P.T@(y-self.ymean),assume_a='pos',check_finite=False)
        return self
    def predict_log(self,D):
        return self.ymean+self._design(D,False)@self.coef
