"""Round-five experimental model. No sample identifier or validation label is used.

Keeps the frozen round-four ensemble and adds two small corrections selected
by development CV. This model has NOT met the 96.5 repeated-CV target.
"""
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import lasso_path
from model import SemifinalRegressor as Round4Regressor
from baseline_model import FEATURES
from sparse_model import SparseCorrection
from iron_shape import IronShape

class SpectralCorrection:
    def __init__(self, alpha=0.0015):
        self.alpha=alpha
        self.frequencies=np.geomspace(.2,100,40)
    def raw(self,X):
        z=self.input_scaler.transform(X[FEATURES])
        q=(z[:,:,None]*self.frequencies).reshape(len(X),-1)
        return np.column_stack([np.sin(q),np.cos(q)])
    def fit(self,X,residual):
        self.input_scaler=StandardScaler().fit(X[FEATURES])
        self.output_scaler=StandardScaler().fit(self.raw(X))
        a=np.asfortranarray(self.output_scaler.transform(self.raw(X)))
        self.mean=np.asarray(residual).mean(0)
        cs=[]
        for j in range(2):
            _,c,_=lasso_path(a,np.asarray(residual)[:,j]-self.mean[j],
                            alphas=[.005,.003,.002,self.alpha],
                            max_iter=1200,tol=2e-4)
            cs.append(c[:,-1])
        self.coef=np.column_stack(cs)
        return self
    def predict(self,X):
        return self.output_scaler.transform(self.raw(X))@self.coef+self.mean

class Round5Regressor:
    def __init__(self, iron_step=.5, spectral_step=.3):
        self.iron_step=iron_step
        self.spectral_step=spectral_step
    def fit(self,X,y):
        X=X[FEATURES];y=np.asarray(y)
        self.round4=Round4Regressor().fit(X,y)
        self.spectral=SpectralCorrection().fit(
            X,np.log(y/self.round4.base_.predict(X)))
        self.iron_models=[]
        self.corrections=[]
        train_time=self.round4.base_.main_.base.tm.predict(X)
        ratio=np.log(y[:,0])-.38*np.log(y[:,1])
        for settings in ({},{'linear':True,'extra_reg':100}):
            im=IronShape(**settings).fit(X,ratio,y[:,1])
            p=np.column_stack([np.exp(im.predict(X)+.38*train_time),np.exp(train_time)])
            correction=SparseCorrection(alpha=.0015,kinds=('triple',None)).fit(X,y,p)
            self.iron_models.append(im);self.corrections.append(correction)
        return self
    def predict_components(self,X):
        X=X[FEATURES]
        base=self.round4.predict(X,'a')
        logtime=np.log(base[:,1]);irons=[]
        for im,c in zip(self.iron_models,self.corrections):
            p=np.column_stack([np.exp(im.predict(X)+.38*logtime),base[:,1]])
            irons.append(c.predict(X,p)[:,0])
        structural_delta=.7*(irons[1]-irons[0])
        spectral=self.spectral.predict(X)
        return base,structural_delta,spectral
    def predict(self,X):
        p,di,ds=self.predict_components(X)
        p=p.copy();p[:,0]+=self.iron_step*di
        return p*np.exp(self.spectral_step*ds)
