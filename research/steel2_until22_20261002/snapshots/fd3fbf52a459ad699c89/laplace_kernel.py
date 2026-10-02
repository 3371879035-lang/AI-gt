"""Fit-local covariance with Laplace-observation latent MAP inference.

The covariance is first estimated by Gaussian marginal likelihood using only
current fit rows. This controlled two-stage estimator is NOT a Laplace evidence
optimization or a full posterior-median approximation. Its final convex loss is
regularized absolute deviation in standardized log-target units, not WMAPE.
"""
import numpy as np
import torch
from scipy.linalg import cho_factor,cho_solve
from threadpoolctl import threadpool_limits
import centered_gp

DEFAULTS=dict(laplace_targets='time',max_admm_iterations=200,admm_tolerance=1e-5)


def latent_laplace_map(kernel,residual,observation_variance,max_iterations=200,
                       tolerance=1e-5,callback=None):
    """ADMM for .5*f.T*K^+*f + sqrt(2/v)*sum(abs(r-f)), f in range(K).

    No K inverse or non-positive-definite factor is required. The returned
    coefficient satisfies f=K*alpha; the factor is I+rho*K and rho=1/v.
    Laplace scale sqrt(v/2) matches the supplied Gaussian noise variance.
    """
    K=np.asarray(kernel,float);r=np.asarray(residual,float);n=len(r)
    v=float(observation_variance)
    if K.shape!=(n,n) or n<1 or not np.isfinite(K).all() or not np.isfinite(r).all():
        raise ValueError('Invalid current-fit kernel/residual')
    if not np.allclose(K,K.T,atol=1e-10,rtol=1e-10):raise ValueError('Asymmetric kernel')
    if not np.isfinite(v) or v<=0 or max_iterations<1 or tolerance<=0:
        raise ValueError('Invalid fit-only noise/solver settings')
    rho=1./v;strength=np.sqrt(2./v)
    factor=cho_factor(np.eye(n)+rho*K,lower=True,check_finite=False)
    z=r.copy();u=np.zeros(n);f=np.zeros(n);alpha=np.zeros(n);trace=[];converged=False
    for iteration in range(1,int(max_iterations)+1):
        if callback:callback()
        previous_z=z.copy();target=r-z-u
        solved=cho_solve(factor,target,check_finite=False)
        alpha=rho*solved;f=target-solved
        prox=r-f-u;z=np.sign(prox)*np.maximum(np.abs(prox)-strength/rho,0.)
        primal=f+z-r;u+=primal
        primal_norm=float(np.linalg.norm(primal));dual_norm=float(rho*np.linalg.norm(z-previous_z))
        primal_limit=np.sqrt(n)*tolerance+tolerance*max(np.linalg.norm(f),np.linalg.norm(z),np.linalg.norm(r))
        dual_limit=np.sqrt(n)*tolerance+tolerance*np.linalg.norm(rho*u)
        objective=.5*float(alpha@f)+strength*float(np.abs(r-f).sum())
        trace.append(dict(iteration=iteration,fit_objective=objective,
            primal_residual_norm=primal_norm,dual_residual_norm=dual_norm,
            primal_limit=float(primal_limit),dual_limit=float(dual_limit)))
        if primal_norm<=primal_limit and dual_norm<=dual_limit:
            converged=True;break
    trace.append(dict(converged=converged,iterations=iteration,
        termination='primal and dual residual tolerances' if converged else 'fixed iteration budget',
        fit_rows=n,laplace_absolute_loss_strength=float(strength),
        gaussian_fit_noise_variance=v,rho=float(rho),
        objective_units='standardized log-target regularized LAD, not physical WMAPE',
        covariance_geometry_fit_by='current-fit Gaussian marginal likelihood, held fixed in ADMM'))
    return alpha,trace


class LaplaceKernelModel:
    def __init__(self,config,prep,field_indices,means,kernels,alphas,yc,ys):
        self.config=config;self.prep=prep;self.field_indices=field_indices
        self.means=means;self.kernels=kernels;self.alphas=alphas;self.yc=yc;self.ys=ys

    def predict(self,x,parent=None):
        with threadpool_limits(limits=1):
            x=np.asarray(x,float);z=self.prep.transform(x).astype(float)
            nominal=np.where(np.isfinite(x[:,self.prep.cat_index]),x[:,self.prep.cat_index],self.prep.center[self.prep.cat_index])
            output=[]
            for indices,mean,kernel,alpha in zip(self.field_indices,self.means,self.kernels,self.alphas):
                q=np.c_[z[:,indices],nominal]
                latent=mean.predict(np.c_[z[:,indices],z[:,21:]])+kernel(q,kernel.reference)@alpha
                output.append(latent)
            return np.exp(np.clip(np.column_stack(output)*self.ys+self.yc,-25,25))

    def save(self,path):torch.save(self.__dict__,path)
    @classmethod
    def load(cls,path):return cls(**torch.load(path,map_location='cpu',weights_only=False))


def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    if (selection_y is None)==(selected_settings is None):raise ValueError('Inner selection or frozen refit, never both')
    cfg={**DEFAULTS,**config}
    if selected_settings is not None:
        for key in DEFAULTS:
            if key in selected_settings:cfg[key]=selected_settings[key]
    if cfg['laplace_targets'] not in ('time','dual','none'):raise ValueError('Unknown observation contrast')
    if not 1<=int(cfg['max_admm_iterations'])<=200 or float(cfg['admm_tolerance'])!=1e-5:
        raise ValueError('Declared fixed solver budget only')
    # Rebuild every fit stage. The historical/final deployment GPs are never
    # loaded here; the geometry and noise estimator use these exact fit rows.
    base_cfg={**cfg,'centered':False,'marginal':'matern32','max_order':3,
              'target_link':'log','target_schema':'time_recipe','n_bins':0}
    base=centered_gp.fit_predict(base_cfg,x,y,parent,query_x,query_parent,names,seed,
        selection_y=selection_y,selected_settings=selected_settings,callback=callback)
    fitted=base['model'];alphas=[];laplace_traces=[]
    with threadpool_limits(limits=1):
        for t,gp in enumerate(fitted.gps):
            replace=cfg['laplace_targets']=='dual' or (cfg['laplace_targets']=='time' and t==1)
            if replace:
                K=gp.kernel_.k1(gp.X_train_)
                variance=float(gp.kernel_.k2.noise_level)+float(gp.alpha)
                alpha,trace=latent_laplace_map(K,gp.y_train_,variance,
                    max_iterations=int(cfg['max_admm_iterations']),tolerance=float(cfg['admm_tolerance']),callback=callback)
                laplace_traces.append(dict(target=('Iron','Time')[t],inference='Laplace latent MAP',trace=trace,
                    covariance_parameters_unchanged=gp.kernel_.theta.tolist()))
            else:
                alpha=gp.alpha_.copy()
                laplace_traces.append(dict(target=('Iron','Time')[t],inference='unchanged Gaussian posterior mean',trace=[],
                    covariance_parameters_unchanged=gp.kernel_.theta.tolist()))
            alphas.append(alpha)
    model_cfg={**fitted.config,**cfg}
    model=LaplaceKernelModel(model_cfg,fitted.prep,fitted.field_indices,fitted.means,
        [gp.kernel_.k1 for gp in fitted.gps],alphas,fitted.yc,fitted.ys)
    settings={**base['selected_settings'],**cfg,'epochs':1,
        'covariance_and_noise_from_current_fit_Gaussian_evidence':True,
        'final_inference_is_latent_MAP_not_full_posterior_median':True,
        'final_fit_LAD_in_log_units_not_exact_physical_WMAPE':True,
        'query_labels_used_for_noise_covariance_or_ADMM':False}
    curves=base['curves']
    curves[-1]['laplace_map_traces']=laplace_traces
    return dict(model=model,prediction=model.predict(query_x),train_prediction=model.predict(x),
        selected_settings=settings,curves=curves)
