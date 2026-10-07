"""Global linear posterior in supervised fit-bound neural feature functions.

No RBF locality or free length scale. Exact current-fit spectral Gaussian
evidence learns two variance parameters; this is not uncertainty calibration,
new representation pretraining, a neural training epoch or a full Dream system.
"""
import numpy as np
import torch
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from expert_residual_gp import FitFeatures

DEFAULTS=dict(representation='warm',max_optimizer_iterations=45)

def scaled_features(features,x):
    sizes=features.group_sizes;weights=np.concatenate([np.full(d,1/np.sqrt(d*len(sizes))) for d in sizes])
    return features.transform(x)*weights

def spectral_objective(theta,eigenvalues,projected):
    amplitude,noise=np.exp(theta);signal=amplitude*eigenvalues;denom=signal+noise
    loss=.5*np.sum(np.log(denom)+projected**2/denom+np.log(2*np.pi))
    multiplier=1/denom-projected**2/denom**2
    grad=.5*np.array([np.sum(multiplier*signal),np.sum(multiplier*noise)])
    return float(loss),grad

def fit_coefficients(z,target,callback=None):
    covariance=z@z.T
    eigenvalues,U=np.linalg.eigh((covariance+covariance.T)/2)
    if float(eigenvalues.min()) < -1e-7:raise ValueError('Feature Gram is not PSD')
    eigenvalues=np.maximum(eigenvalues,0);projected=U.T@target;trace=[]
    def objective(theta):
        if callback:callback()
        value,grad=spectral_objective(theta,eigenvalues,projected)
        trace.append(dict(negative_log_marginal_likelihood=value,fit_rows=len(z)))
        return value,grad
    result=minimize(objective,np.log([.1,1.]),jac=True,method='L-BFGS-B',
        bounds=[(np.log(1e-6),np.log(1000.))]*2,options={'maxiter':45,'ftol':1e-9})
    amplitude,noise=np.exp(result.x)
    coefficient=amplitude*z.T@(U@(projected/(amplitude*eigenvalues+noise)))
    trace.append(dict(optimizer_success=bool(result.success),iterations=int(result.nit),termination=str(result.message),
        signal_variance=float(amplitude),noise_variance=float(noise),
        effective_degrees_of_freedom=float(np.sum(amplitude*eigenvalues/(amplitude*eigenvalues+noise))),
        gram_numerical_rank=int(np.sum(eigenvalues>max(float(eigenvalues.max()),1)*1e-10)),
        feature_channels=z.shape[1],covariance='global balanced linear feature Gram',fit_rows=len(z)))
    return coefficient,trace

class SpectralResidualModel:
    def __init__(self,config,features,coefficient,center,scale):
        self.config=config;self.features=features;self.coefficient=coefficient;self.center=center;self.scale=scale

    def predict(self,x,parent=None):
        if parent is None or np.asarray(parent).shape!=(len(x),2) or not np.isfinite(parent).all():
            raise ValueError('Matching parent Nx2 required')
        with threadpool_limits(limits=1):
            delta=self.center+self.scale*(scaled_features(self.features,x)@self.coefficient)
            out=np.asarray(parent,float).copy();out[:,1]+=delta;return out

    def save(self,path):torch.save({**self.__dict__,'features':self.features.export()},path)
    @classmethod
    def load(cls,path):
        state=torch.load(path,map_location='cpu',weights_only=False)
        state['features']=FitFeatures.restore(state['features']);return cls(**state)

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    torch.set_num_threads(1)
    if (selection_y is None)==(selected_settings is None):raise ValueError('Inner selection OR frozen refit')
    c={**DEFAULTS,**config}
    if c['representation'] not in ('warm','raw') or int(c['max_optimizer_iterations'])!=45:
        raise ValueError('Declared origin and budget only')
    if selected_settings is not None and any(selected_settings[k]!=c[k] for k in DEFAULTS):
        raise ValueError('Refit mechanism changed')
    x,y,parent,query_x,query_parent=[np.asarray(v,float) for v in (x,y,parent,query_x,query_parent)]
    if y.shape!=(len(x),2) or parent.shape!=y.shape or query_parent.shape!=(len(query_x),2):raise ValueError('Invalid shapes')
    if not all(np.isfinite(v).all() for v in (y,parent,query_parent)):raise ValueError('Invalid targets/parent')
    with threadpool_limits(limits=1):
        features=FitFeatures(c,x,query_x,names,seed);z=scaled_features(features,x)
        residual=y[:,1]-parent[:,1];center=float(np.median(residual));scale=max(float(np.std(residual)),1e-4)
        coefficient,trace=fit_coefficients(z,(residual-center)/scale,callback)
        clean={k:v for k,v in c.items() if k not in ('warm_entries','fit_idx','query_idx')}
        model=SpectralResidualModel(clean,features,coefficient,center,scale)
        settings={**DEFAULTS,**clean,'epochs':1,'parent_used':True,'target_order':['Iron','Time'],
            'Iron_unchanged':True,'bodies_frozen':True,'global_linear_function_covariance':True,
            'query_or_selection_labels_used_for_covariance_evidence':False}
        curves=[dict(epoch=1,fit_spectral_trace=trace,expert_group_sizes=list(features.group_sizes),
            physical_residual_center=center,physical_residual_scale=scale,
            query_labels_not_used=True,selection_labels_not_used_for_fit=True)]
        return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),
                    selected_settings=settings,curves=curves)
