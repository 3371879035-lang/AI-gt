"""Second-round additive-kernel hypotheses; no hidden labels or leaderboard fitting."""
from core import *
from scipy.linalg import cho_factor,cho_solve

class AdditiveKRR:
    def __init__(self,gamma=.2,alpha=.03,pair=None,pair_weight=0.):
        self.gamma=gamma;self.alpha=alpha;self.pair=pair;self.pair_weight=pair_weight
    def kernel(self,X,Z):
        K=np.zeros((len(X),len(Z)));pair={}
        for j in range(X.shape[1]):
            A=np.exp(-self.gamma*(X[:,j,None]-Z[None,:,j])**2)
            K+=A/X.shape[1]
            if self.pair is not None and j in self.pair:pair[j]=A
        if self.pair is not None and self.pair_weight:
            K+=self.pair_weight*pair[self.pair[0]]*pair[self.pair[1]]
        return K
    def fit(self,X,y):
        self.scaler=StandardScaler().fit(X);self.X=self.scaler.transform(X);self.mean=float(np.mean(y))
        K=self.kernel(self.X,self.X);K.flat[::len(K)+1]+=self.alpha
        self.coef=cho_solve(cho_factor(K,lower=True,check_finite=False),np.asarray(y)-self.mean,check_finite=False)
        return self
    def predict(self,X):return self.mean+self.kernel(self.scaler.transform(X),self.X)@self.coef

class AdditiveCandidate:
    def __init__(self,spec,anchor):self.spec=dict(spec);self.anchor=anchor
    def fit(self,D):
        s=self.spec;self.target=s['target'];self.c=s.get('c',0.);self.cols=UC if self.c else (IC if self.target==0 else TC)
        y=np.log(D.tap_iron.to_numpy(float) if self.target==0 else D.tap_time_len.to_numpy(float))
        if self.c:y-=self.c*np.log(D.tap_time_len.to_numpy(float))
        pair=[self.cols.index('coal_rate'),self.cols.index('all_quality')] if s['pair_weight'] else None
        self.main=AdditiveKRR(s['gamma'],s['alpha'],pair,s['pair_weight']).fit(D[self.cols].to_numpy(float),y)
        return self
    def raw(self,D,base=None):
        base=base or self.anchor.predict_all(D)
        p=self.main.predict(D[self.cols].to_numpy(float))
        if self.c:p+=self.c*np.log(base['V7A'][:,1])
        return np.exp(p)
    def predict(self,D,weight=None,base=None):
        base=base or self.anchor.predict_all(D);w=self.spec.get('weight',.5) if weight is None else weight
        out=base['V7A'].copy();out[:,self.target]=(1-w)*out[:,self.target]+w*self.raw(D,base)
        return out

def specs():
    result=[]
    for target,c in [(0,.35),(1,0.)]:
        for gamma in [.05,.2,1.]:
            for alpha in [.003,.03,.3]:
                for pw in [0.,.25]:
                    name=f'addk_t{target}_g{gamma:g}_a{alpha:g}_p{pw:g}'
                    result.append(dict(name=name,target=target,c=c,gamma=gamma,alpha=alpha,pair_weight=pw,weights=[.25,.5,1.]))
    return result
