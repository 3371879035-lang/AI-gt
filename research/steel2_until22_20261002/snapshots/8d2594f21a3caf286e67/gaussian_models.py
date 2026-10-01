"""Fit-only Gaussian processes: ARD geometry and explicit learned observation noise.

Linear conditional mean fitted on this stage's labels; GP fits its residuals.
Compare one covariance learned jointly from both targets to separate target
covariances. Neither variant uses a W07/deployment teacher or query labels.
"""
import numpy as np
import torch
from scipy.optimize import minimize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel,Matern,WhiteKernel
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from model_common import Preprocessor


class GaussianModel:
    def __init__(self,config,prep,mean,gps,yc,ys):
        self.config=config;self.prep=prep;self.mean=mean;self.gps=gps;self.yc=yc;self.ys=ys
    def predict(self,x,parent=None):
        with threadpool_limits(limits=1):
            z=self.prep.transform(x).astype(float);base=self.mean.predict(z)
            correction=self.gps[0].predict(z) if self.config['shared_covariance'] else np.column_stack([g.predict(z) for g in self.gps])
            return (base+correction)*self.ys+self.yc
    def save(self,path):torch.save(self.__dict__,path)
    @classmethod
    def load(cls,path):return cls(**torch.load(path,map_location='cpu',weights_only=False))


DEFAULTS=dict(shared_covariance=True,max_optimizer_iterations=65,n_bins=0)


def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    if (selection_y is None)==(selected_settings is None):raise ValueError('Inner selection or frozen refit, never both')
    c={**DEFAULTS,**config}
    if selected_settings is not None:
        for key in DEFAULTS:
            if key in selected_settings:c[key]=selected_settings[key]
    prep=Preprocessor(x,names,0);z=prep.transform(x).astype(float);y=np.asarray(y,float)
    yc=np.median(y,axis=0);ys=np.maximum(y.std(0),1e-3);ny=(y-yc)/ys;trace=[]
    def optimizer(objective,initial,bounds):
        def fn(theta):
            if callback:callback()
            v,g=objective(theta,eval_gradient=True);trace.append(dict(log_marginal_loss=float(v),fit_rows=len(x)))
            return v,g
        result=minimize(fn,initial,jac=True,bounds=bounds,method='L-BFGS-B',options=dict(maxiter=int(c['max_optimizer_iterations']),ftol=1e-8))
        return result.x,result.fun
    with threadpool_limits(limits=1):
        mean=Ridge(alpha=1.).fit(z,ny);residual=ny-mean.predict(z)
        targets=[residual] if c['shared_covariance'] else [residual[:,i] for i in range(2)]
        gps=[]
        for values in targets:
            if callback:callback()
            kernel=ConstantKernel(.1,(.001,3.))*Matern(length_scale=np.ones(z.shape[1])*2.,length_scale_bounds=(.5,40.),nu=2.5)+WhiteKernel(.03,(.001,.5))
            gp=GaussianProcessRegressor(kernel=kernel,alpha=1e-6,optimizer=optimizer,normalize_y=False,random_state=int(seed),copy_X_train=True)
            gp.fit(z,values)
            # Do not serialize a local optimizer closure. Inference needs only
            # learned kernel, fit X, alpha and Cholesky; future refit re-creates it.
            gp.optimizer='fmin_l_bfgs_b';gps.append(gp)
    model=GaussianModel(c,prep,mean,gps,yc,ys)
    return dict(model=model,prediction=model.predict(query_x),train_prediction=model.predict(x),
        selected_settings={**c,'epochs':1,'parent_used':False,'fit_only_marginal_likelihood':True,'target_order':['Iron','Time']},
        curves=[dict(epoch=1,optimizer_trace=trace,learned_kernels=[str(g.kernel_) for g in gps],query_labels_used_by_optimizer=False)])
