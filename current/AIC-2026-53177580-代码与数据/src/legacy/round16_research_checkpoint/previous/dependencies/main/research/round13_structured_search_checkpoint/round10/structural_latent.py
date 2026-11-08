"""Latent input regimes with fold-local soft gates and residual specialists.

The gating model is learned from features only. Response corrections fit on
explicitly supplied residuals; round-ten experiments use real inner-OOF
baseline predictions, so training-sample overfit is not their offset.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import Ridge

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'round9'))
from structural_dictionary import StructuralDictionary, NUMERIC_FEATURES


class LatentGateBasis:
    def __init__(self, components=4, dimension=8, coordinate='raw', covariance='full'):
        self.components=components;self.dimension=dimension
        self.coordinate=coordinate;self.covariance=covariance

    def fit(self,X,baseline):
        a=X[NUMERIC_FEATURES].to_numpy()
        self.input_transform=(StandardScaler() if self.coordinate=='raw' else
            QuantileTransformer(n_quantiles=min(300,len(X)),output_distribution='normal',random_state=1047))
        a=self.input_transform.fit_transform(a)
        self.pca=PCA(n_components=self.dimension,whiten=True,svd_solver='full').fit(a)
        z=self.pca.transform(a)
        self.gate=GaussianMixture(n_components=self.components,covariance_type=self.covariance,
                                 reg_covar=.02,n_init=2,max_iter=200,random_state=1047).fit(z)
        self.reference=StructuralDictionary().fit(X,baseline,target=0)
        c=self.reference._core(X)[1]
        self.core_mean=c.mean(0);self.core_std=np.maximum(c.std(0),1e-8)
        self.spout_mean=float((X.spout_no.to_numpy()==2).mean())
        self.training_component_mass=self.gating(X).sum(0)
        return self

    def gating(self,X):
        a=self.input_transform.transform(X[NUMERIC_FEATURES].to_numpy())
        return self.gate.predict_proba(self.pca.transform(a))

    def transform(self,X,local='offset'):
        gates=self.gating(X)
        spout=(X.spout_no.to_numpy()==2).astype(float)-self.spout_mean
        parts=[np.ones((len(X),1)),spout[:,None]]
        if local=='main':
            core=(self.reference._core(X)[1]-self.core_mean)/self.core_std
            parts.append(core)
        values=np.column_stack(parts)
        return (gates[:,:,None]*values[:,None,:]).reshape(len(X),-1)


class LatentRegimeCorrection:
    def __init__(self,components=4,dimension=8,coordinate='raw',covariance='full',
                 local='offset',loss='ridge',penalty=300.):
        self.components=components;self.dimension=dimension;self.coordinate=coordinate
        self.covariance=covariance;self.local=local;self.loss=loss;self.penalty=penalty

    def fit(self,X,y,baseline,offset,basis=None):
        self.basis=(LatentGateBasis(self.components,self.dimension,self.coordinate,self.covariance)
                    .fit(X,baseline)) if basis is None else basis
        raw=self.basis.transform(X,self.local);y=np.asarray(y);offset=np.asarray(offset)
        self.y_scale=y.mean(0);self.rms=[];self.coef=[];self.optimization=[]
        for j in range(2):
            a=raw*offset[:,[j]]/self.y_scale[j]
            rms=np.maximum(np.sqrt(np.mean(a*a,axis=0)),1e-9)
            a=a/rms
            r=(y[:,j]-offset[:,j])/self.y_scale[j]
            if self.loss=='ridge':
                model=Ridge(alpha=self.penalty,fit_intercept=False).fit(a,r)
                coef=model.coef_
                status={'loss':'squared','penalty':self.penalty}
            else:
                smoothing=.003
                def objective(coef):
                    error=a@coef-r;value=np.sqrt(error*error+smoothing*smoothing)
                    return float(value.mean()+.5*self.penalty*np.dot(coef,coef)), a.T@(error/value)/len(r)+self.penalty*coef
                fit=minimize(objective,np.zeros(a.shape[1]),jac=True,method='L-BFGS-B',
                             options={'maxiter':300,'ftol':1e-12,'gtol':1e-8})
                coef=fit.x
                status={'loss':'smooth_LAD','penalty':self.penalty,'smoothing':smoothing,
                        'success':bool(fit.success),'iterations':int(fit.nit),'objective':float(fit.fun)}
            self.rms.append(rms);self.coef.append(coef);self.optimization.append(status)
        return self

    def predict_delta(self,X,baseline_predictions):
        raw=self.basis.transform(X,self.local);base=np.asarray(baseline_predictions)
        return np.column_stack([self.y_scale[j]*(raw*base[:,[j]]/self.y_scale[j]/self.rms[j])@self.coef[j]
                                for j in range(2)])
