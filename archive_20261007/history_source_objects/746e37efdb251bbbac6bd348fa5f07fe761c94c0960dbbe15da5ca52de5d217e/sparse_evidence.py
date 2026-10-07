"""Fit-only empirical-Bayes relevance on explicit global interaction functions.

Independent statistical origin and an OOF-residual version. Feature-wise ARD
posterior shrinkage is learned by fit marginal evidence, never official scores,
query labels, or a development-alpha grid. Earlier polynomial failures remain
negative evidence; this tests a different relevance/noise estimator, not a new
claim that polynomial feature space has never been explored.
"""
import numpy as np
import joblib
from sklearn.linear_model import ARDRegression
from threadpoolctl import threadpool_limits
from model_common import Preprocessor

DEFAULTS=dict(interactions=True,target_mode='direct',max_iter=200)

class SparseEvidence:
    def __init__(self,config,prep):
        self.config=config;self.prep=prep
    def basis(self,x):
        z=self.prep.transform(x).astype(float);num=z[:,:21];cat=z[:,21:-1]
        blocks=[num,num*num,cat]
        if self.config['interactions']:
            i,j=np.triu_indices(21,k=1);blocks.append(num[:,i]*num[:,j])
            blocks.append((num[:,:,None]*cat[:,None,:]).reshape(len(x),-1))
        return np.concatenate(blocks,1)
    def design(self,x):return (self.basis(x)-self.center)/self.scale
    def predict(self,x,parent=None):
        with threadpool_limits(limits=1):
            z=self.design(x);p=np.column_stack([m.predict(z) for m in self.models])*self.ys+self.yc
        if self.config['target_mode']=='parent_residual':
            if np.asarray(parent).shape!=p.shape:raise ValueError('Residual prediction requires matching parent')
            p=p+parent
        return p
    def save(self,path):joblib.dump(self.__dict__,path)
    @classmethod
    def load(cls,path):
        model=cls.__new__(cls);model.__dict__.update(joblib.load(path));return model

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    if (selection_y is None)==(selected_settings is None):raise ValueError('Inner labels OR fixed refit settings, never both')
    c={**DEFAULTS,**config}
    if selected_settings is not None:
        for key in DEFAULTS:
            if key in selected_settings:c[key]=selected_settings[key]
    x=np.asarray(x,float);y=np.asarray(y,float)
    if len(x)<3 or y.shape!=(len(x),2) or not np.isfinite(y).all():raise ValueError('Invalid fit targets')
    residual=c['target_mode']=='parent_residual'
    if residual and np.asarray(parent).shape!=y.shape:raise ValueError('Fit OOF parent missing')
    target=y-parent if residual else y
    model=SparseEvidence(c,Preprocessor(x,names,n_bins=0))
    basis=model.basis(x);model.center=basis.mean(0);model.scale=np.maximum(basis.std(0),1e-6)
    model.yc=target.mean(0);model.ys=np.maximum(target.std(0),1e-3);z=model.design(x)
    model.models=[];trace=[]
    with threadpool_limits(limits=1):
        for j in range(2):
            if callback:callback()
            m=ARDRegression(max_iter=int(c['max_iter']),compute_score=True)
            m.fit(z,(target[:,j]-model.yc[j])/model.ys[j]);model.models.append(m)
            scores=np.asarray(m.scores_)
            trace.append(dict(target=j,iterations=int(m.n_iter_),basis_columns=basis.shape[1],
                active_coefficients=int((m.lambda_<m.threshold_lambda).sum()),noise_precision=float(m.alpha_),
                first_evidence=float(scores[0]),last_evidence=float(scores[-1]),
                fit_marginal_evidence_only=True))
    if not all(np.isfinite(m.coef_).all() for m in model.models):raise FloatingPointError('Nonfinite posterior coefficients')
    settings={**c,'epochs':1,'fit_local_preprocessing':True,'parent_used':residual,
        'target_order':['Iron','Time'],'query_or_selection_used_for_evidence':False,
        'posterior_rebuilt_current_fit':True,'architecture_inspired_not_exact_paper_reproduction':True}
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),
                selected_settings=settings,curves=[dict(epoch=1,posterior=trace,fit_rows=len(x),query_targets_not_used=True)])
