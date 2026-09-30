from __future__ import annotations
import numpy as np
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.linear_model import Ridge
from scipy.linalg import block_diag, solve
from core import UC
from additive import AdditiveCandidate
from core import Anchor, SEEDS

IRON35=dict(name='v10_i35',target=0,c=.35,gamma=1.,alpha=.3,pair_weight=0.,weight=.5)
IRON50=dict(name='v10_i50',target=0,c=.50,gamma=1.,alpha=.3,pair_weight=0.,weight=.5)
TIME=dict(name='v10_t',target=1,c=0.,gamma=1.,alpha=.03,pair_weight=.25,weight=.75)

V16_TIME_COLS=[
    'total_press_diff','upper_press_diff','lower_press_diff',
    'furnace_throat_temp','hot_air_temp','coal_rate','all_quality',
    'air_press_ratio','spout_no','coke_rate'
]
V16_TIME_PAIRS=[
    ('coal_rate','all_quality'),
    ('lower_press_diff','coke_rate'),
    ('upper_press_diff','coke_rate')
]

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


def combine_v10(base,time_raw,z35,z50):
    base=np.asarray(base,float); time_raw=np.asarray(time_raw,float)
    tp=.25*base[:,1]+.75*time_raw
    r35=np.exp(np.asarray(z35,float)+.35*np.log(tp))
    r50=np.exp(np.asarray(z50,float)+.50*np.log(tp))
    iron=.5*base[:,0]+.5*np.sqrt(r35*r50)
    out=np.c_[iron,tp]
    if not np.isfinite(out).all() or (out<=0).any():raise ValueError('invalid V10')
    return out


def fit_pipeline(D):
    # V10 ancestry
    anchor=Anchor(seeds=SEEDS,historical=False).fit(D)
    i35=AdditiveCandidate(IRON35,anchor).fit(D)
    i50=AdditiveCandidate(IRON50,anchor).fit(D)
    tm=AdditiveCandidate(TIME,anchor).fit(D)
    # Exact V15 IMQ pair branch
    yjoint=np.c_[np.log(D.tap_iron.to_numpy(float)),np.log(D.tap_time_len.to_numpy(float))]
    v15_imq=IMQJointBasis().fit(D,yjoint)
    # V16 Time branch
    v16_time=PSplineTime().fit(D,np.log(D.tap_time_len.to_numpy(float)))
    return {
        'version':'V16_pressure_cross_target_96.4618',
        'anchor':anchor,'i35':i35,'i50':i50,'time':tm,
        'v15_imq':v15_imq,'v16_time':v16_time,
        'config':{
            'v15_imq':{'gamma':.5,'centers':13,'alpha':.3,'qlo':.04,'qhi':.96,'pair':['fuel_rate','all_quality'],'blend':.5},
            'v16_time':{'cols':V16_TIME_COLS,'pairs':V16_TIME_PAIRS,'centers':17,'alpha':10.,'pair_alpha':1.,'blend':.35},
            'cross_target':{'c':1.5,'weight':.5}
        }
    }


def predict_pipeline(bundle,D,return_intermediates=False):
    base=bundle['anchor'].predict_all(D)['V7A']
    traw=bundle['time'].raw(D,{'V7A':base})
    z35=bundle['i35'].main.predict(D[bundle['i35'].cols].to_numpy(float))
    z50=bundle['i50'].main.predict(D[bundle['i50'].cols].to_numpy(float))
    v10=combine_v10(base,traw,z35,z50)

    q=bundle['v15_imq'].predict(D)
    raw15=np.exp(q[:,0]-.35*q[:,1]+.35*np.log(v10[:,1]))
    v15=np.c_[.5*v10[:,0]+.5*raw15,v10[:,1]]

    raw_time=np.exp(bundle['v16_time'].predict_log(D))
    new_t=.65*v15[:,1]+.35*raw_time
    old_latent=(v15[:,0]-.5*v10[:,0])/.5
    prop_i=.5*v10[:,0]+.5*old_latent*(new_t/v15[:,1])**1.5
    new_i=.5*v15[:,0]+.5*prop_i
    v16=np.c_[new_i,new_t]
    if not np.isfinite(v16).all() or (v16<=0).any():raise ValueError('invalid V16')
    if return_intermediates:return {'V10':v10,'V15':v15,'V16':v16}
    return v16
