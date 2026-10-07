"""Additive-GP-inspired smooth low-dimensional interaction covariance.

Original CPU implementation of normalized sums of distinct-field RBF kernel
products. Fit-only marginal likelihood learns interaction-order variances,
field scales and observation noise. No pretrained model or external samples.
"""
import math
import numpy as np
import torch
from scipy.optimize import minimize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import WhiteKernel
from interaction_kernel import InteractionKernel
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from model_common import Preprocessor
TIME_FIELDS=('total_press_diff','upper_press_diff','lower_press_diff',
 'furnace_throat_temp','hot_air_temp','coal_rate','all_quality',
 'air_press_ratio','spout_no','coke_rate')

class InteractionGPModel:
    def __init__(self,config,prep,field_indices,means,gps,yc,ys):
        self.config=config;self.prep=prep;self.field_indices=field_indices
        self.means=means;self.gps=gps;self.yc=yc;self.ys=ys
    def representation(self,x):
        z=self.prep.transform(x).astype(float)
        # Nominal spout codes use equality only inside the kernel. The mean
        # consumes the actual fit-bound one-hot representation, never codes.
        filled=np.where(np.isfinite(x),x,self.prep.center)
        nominal=filled[:,self.prep.cat_index]
        return z,nominal
    def predict(self,x,parent=None):
        with threadpool_limits(limits=1):
            z,nominal=self.representation(np.asarray(x,float));pred=[]
            for t,indices in enumerate(self.field_indices):
                q=np.c_[z[:,indices],nominal];mean_x=np.c_[z[:,indices],z[:,21:]]
                p=(self.means[t].predict(mean_x)+self.gps[t].predict(q))*self.ys[t]+self.yc[t]
                if self.config['target_link']=='log':p=np.exp(np.clip(p,-25,25))
                pred.append(p)
            return np.column_stack(pred)
    def save(self,path):torch.save(self.__dict__,path)
    @classmethod
    def load(cls,path):return cls(**torch.load(path,map_location='cpu',weights_only=False))

DEFAULTS=dict(max_order=3,target_schema='time_recipe',target_link='identity',
              max_optimizer_iterations=45,n_bins=0)
def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    if (selection_y is None)==(selected_settings is None):raise ValueError('Inner selection or frozen refit, never both')
    c={**DEFAULTS,**config}
    if selected_settings is not None:
        for key in DEFAULTS:
            if key in selected_settings:c[key]=selected_settings[key]
    x=np.asarray(x,float);y=np.asarray(y,float)
    if y.shape!=(len(x),2) or not np.isfinite(y).all():raise ValueError('Invalid fit targets')
    if c['target_link']=='log':
        if (y<=0).any():raise ValueError('Log link requires positive official fit targets')
        target=np.log(y)
    elif c['target_link']=='identity':target=y
    else:raise ValueError('Unknown target link')
    if c['target_schema'] not in ('time_recipe','all_fields'):raise ValueError('Unknown target schema')
    if int(c['max_order']) not in (1,3):raise ValueError('Frozen additive vs interaction mechanisms only')
    prep=Preprocessor(x,names,0);z=prep.transform(x).astype(float)
    nominal=np.where(np.isfinite(x[:,prep.cat_index]),x[:,prep.cat_index],prep.center[prep.cat_index])
    fields=[names[i] for i in prep.num_indices]
    field_indices=[list(range(21)),[i for i,n in enumerate(fields) if n in TIME_FIELDS] if c['target_schema']=='time_recipe' else list(range(21))]
    yc=np.median(target,0);ys=np.maximum(target.std(0),1e-6);ny=(target-yc)/ys
    means=[];gps=[];traces=[]
    with threadpool_limits(limits=1):
        for t,indices in enumerate(field_indices):
            trace=[];mean_x=np.c_[z[:,indices],z[:,21:]];q=np.c_[z[:,indices],nominal]
            mean=Ridge(alpha=1.).fit(mean_x,ny[:,t]);residual=ny[:,t]-mean.predict(mean_x)
            def optimizer(objective,initial,bounds):
                def fn(theta):
                    if callback:callback()
                    value,gradient=objective(theta,eval_gradient=True)
                    trace.append(dict(log_marginal_loss=float(value),fit_rows=len(x)))
                    return value,gradient
                opt=minimize(fn,initial,jac=True,bounds=bounds,method='L-BFGS-B',options=dict(maxiter=int(c['max_optimizer_iterations']),ftol=1e-8))
                trace.append(dict(optimizer_success=bool(opt.success),iterations=int(opt.nit),termination=str(opt.message),fit_rows=len(x)))
                return opt.x,opt.fun
            order=int(c['max_order']);kernel=InteractionKernel(np.full(q.shape[1],2.),np.array([.1]+[.05]*(order-1)),max_order=order)+WhiteKernel(.03,(.001,.5))
            gp=GaussianProcessRegressor(kernel=kernel,alpha=1e-6,optimizer=optimizer,normalize_y=False,copy_X_train=True,random_state=int(seed))
            gp.fit(q,residual);gp.optimizer='fmin_l_bfgs_b';means.append(mean);gps.append(gp)
            traces.append(dict(target=('Iron','Time')[t],optimizer_trace=trace,kernel_theta=gp.kernel_.theta.tolist(),fit_only=True))
    model=InteractionGPModel(c,prep,field_indices,means,gps,yc,ys)
    settings={**c,'epochs':1,'parent_used':False,'fit_only_marginal_likelihood':True,'target_order':['Iron','Time'],
      'nominal_category_equality_kernel':True,'query_labels_used_by_optimizer':False,'low_dimensional_covariance_not_full_ARD_Matern':True}
    return dict(model=model,prediction=model.predict(query_x),train_prediction=model.predict(x),selected_settings=settings,
      curves=[dict(epoch=1,fit_optimizer_traces=traces,selection_query_did_not_select_kernel_parameters=True)])
