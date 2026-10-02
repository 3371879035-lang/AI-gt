"""Shared latent and target-private GP functions, with actual output blocks.

Architecture-inspired original implementation, not a full paper reproduction.
All transforms, mean functions, kernels and noise use current fit rows only.
White observation correlation is deliberately absent from query-to-fit kernels.
"""
import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from fit_centered_kernel import FitCenteredKernel
from model_common import Preprocessor

TIME_FIELDS=('total_press_diff','upper_press_diff','lower_press_diff',
 'furnace_throat_temp','hot_air_temp','coal_rate','all_quality',
 'air_press_ratio','spout_no','coke_rate')
DEFAULTS=dict(coupling='function',max_optimizer_iterations=45,n_bins=0,
              target_link='log',target_schema='time_recipe')


class JointCovariance:
    """Nonseparable sum of shared and private positive semidefinite functions.

    The joint covariance is 2n by 2n, but its full parameter derivative tensor
    is never constructed. At most one n by n kernel-gradient tensor is live.
    """
    def __init__(self,q_shared,q_iron,q_time,coupling):
        if coupling not in ('function','diagonal','noise'):
            raise ValueError('Unknown actual coupling control')
        self.q=[np.asarray(q,float).copy() for q in (q_shared,q_iron,q_time)]
        if len({len(q) for q in self.q})!=1:raise ValueError('Mismatched fit rows')
        self.coupling=coupling;self.n=len(q_shared)
        self.kernels=[FitCenteredKernel(np.full(q.shape[1],2.),np.array([.1,.05,.05]),
            reference=q.copy(),centered=False,marginal='matern32') for q in self.q]
        sizes=[self.q[0].shape[1],len(self.kernels[1].theta),len(self.kernels[2].theta)]
        cuts=np.r_[0,np.cumsum(sizes)].astype(int)
        self.slices=[slice(cuts[i],cuts[i+1]) for i in range(3)]
        self.tail=int(cuts[-1])
        self.initial=np.r_[self.kernels[0].theta[:sizes[0]],self.kernels[1].theta,
            self.kernels[2].theta,np.log(.3),0.,np.log(.3),np.log(.03),np.log(.03),0.]
        self.bounds=np.r_[self.kernels[0].bounds[:sizes[0]],self.kernels[1].bounds,
            self.kernels[2].bounds,
            [[np.log(.03),np.log(2.)],[-1.5,1.5] if coupling=='function' else [0.,0.],
             [np.log(.03),np.log(2.)],[np.log(.001),np.log(.5)],
             [np.log(.001),np.log(.5)],[-2.,2.] if coupling=='noise' else [0.,0.]]]

    def components(self,theta):
        theta=np.asarray(theta,float)
        if theta.shape!=self.initial.shape:raise ValueError('Invalid joint parameter schema')
        for i,(kernel,s) in enumerate(zip(self.kernels,self.slices)):
            kernel.theta=np.r_[theta[s],np.log([.1,.05,.05])] if i==0 else theta[s]
        la,b,lc,ln0,ln1,raw_rho=theta[self.tail:]
        if self.coupling!='function' and b!=0:raise ValueError('Diagonal mixing control has nonzero coupling')
        if self.coupling!='noise' and raw_rho!=0:raise ValueError('Independent noise control has nonzero correlation')
        a,c=np.exp(la),np.exp(lc);B=np.array([[a*a,a*b],[a*b,b*b+c*c]])
        n0,n1=np.exp(ln0),np.exp(ln1);rho=np.tanh(raw_rho)
        cross=rho*np.sqrt(n0*n1)
        noise=np.array([[n0,cross],[cross,n1]])
        return B,noise,(a,b,c,rho)

    def covariance(self,theta):
        B,noise,_=self.components(theta)
        ks,k0,k1=[k(q) for k,q in zip(self.kernels,self.q)]
        diagonal=np.eye(self.n)
        k00=B[0,0]*ks+k0+(noise[0,0]+1e-6)*diagonal
        k11=B[1,1]*ks+k1+(noise[1,1]+1e-6)*diagonal
        k01=B[0,1]*ks+noise[0,1]*diagonal
        return np.block([[k00,k01],[k01.T,k11]]),ks,B,noise

    def objective(self,theta,residual,gradient=True):
        matrix,ks,B,noise=self.covariance(theta)
        factor=cho_factor(matrix,lower=True,check_finite=False)
        alpha=cho_solve(factor,residual,check_finite=False)
        value=.5*float(residual@alpha)+np.log(np.diag(factor[0])).sum()+self.n*np.log(2*np.pi)
        if not gradient:return float(value)
        H=.5*(cho_solve(factor,np.eye(2*self.n),check_finite=False)-np.outer(alpha,alpha))
        h00,h11=H[:self.n,:self.n],H[self.n:,self.n:]
        hoff=H[:self.n,self.n:]+H[self.n:,:self.n]
        contractions=[B[0,0]*h00+B[1,1]*h11+B[0,1]*hoff,h00,h11]
        grad=np.empty_like(theta)
        for i,(kernel,q,s,h) in enumerate(zip(self.kernels,self.q,self.slices,contractions)):
            _,derivative=kernel(q,eval_gradient=True)
            count=s.stop-s.start
            grad[s]=np.einsum('ij,ijk->k',h,derivative[:,:,:count],optimize=False)
            del derivative
        a,b,c,rho=self.components(theta)[2]
        t00=float(np.sum(h00*ks));t11=float(np.sum(h11*ks));toff=float(np.sum(hoff*ks))
        diag_off=float(np.trace(hoff))
        grad[self.tail:]=[
            2*a*a*t00+a*b*toff,
            a*toff+2*b*t11 if self.coupling=='function' else 0.,
            2*c*c*t11,
            noise[0,0]*np.trace(h00)+.5*noise[0,1]*diag_off,
            noise[1,1]*np.trace(h11)+.5*noise[0,1]*diag_off,
            (1-rho*rho)*np.sqrt(noise[0,0]*noise[1,1])*diag_off if self.coupling=='noise' else 0.]
        return float(value),grad

    def posterior(self,theta,residual):
        matrix,_,B,noise=self.covariance(theta)
        return cho_solve(cho_factor(matrix,lower=True,check_finite=False),residual,check_finite=False),B,noise


class CoupledGPModel:
    def __init__(self,config,prep,indices,means,kernels,yc,ys,alpha,B,noise,theta):
        self.config=config;self.prep=prep;self.indices=indices;self.means=means
        self.kernels=kernels;self.yc=yc;self.ys=ys;self.alpha=alpha
        self.B=B;self.noise=noise;self.theta=theta

    def predict(self,x,parent=None):
        with threadpool_limits(limits=1):
            x=np.asarray(x,float);z=self.prep.transform(x).astype(float)
            nominal=np.where(np.isfinite(x[:,self.prep.cat_index]),x[:,self.prep.cat_index],
                             self.prep.center[self.prep.cat_index])
            qs=[np.c_[z[:,indices],nominal] for indices in (self.indices[1],self.indices[0],self.indices[1])]
            ks,k0,k1=[kernel(q,kernel.reference) for kernel,q in zip(self.kernels,qs)]
            n=len(self.alpha)//2;ai,at=self.alpha[:n],self.alpha[n:]
            m=[mean.predict(np.c_[z[:,indices],z[:,21:]]) for mean,indices in zip(self.means,self.indices)]
            # No white observation kernel between new query rows and fit rows.
            iron=m[0]+(self.B[0,0]*ks+k0)@ai+self.B[0,1]*ks@at
            time=m[1]+self.B[0,1]*ks@ai+(self.B[1,1]*ks+k1)@at
            return np.exp(np.clip(np.c_[iron,time]*self.ys+self.yc,-25,25))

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
    if cfg['target_link']!='log' or cfg['target_schema']!='time_recipe' or cfg['n_bins']!=0:
        raise ValueError('Frozen log-target schema only')
    if not 1<=int(cfg['max_optimizer_iterations'])<=45:raise ValueError('Fixed single-start budget exceeds45')
    x=np.asarray(x,float);y=np.asarray(y,float)
    if len(x)<3 or y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any():
        raise ValueError('Invalid positive current-fit targets')
    prep=Preprocessor(x,names,0);z=prep.transform(x).astype(float)
    fields=[names[i] for i in prep.num_indices]
    indices=[list(range(21)),[i for i,name in enumerate(fields) if name in TIME_FIELDS]]
    if len(indices[1])!=9:raise ValueError('Declared Time fields missing')
    nominal=np.where(np.isfinite(x[:,prep.cat_index]),x[:,prep.cat_index],prep.center[prep.cat_index])
    target=np.log(y);yc=np.median(target,0);ys=np.maximum(target.std(0),1e-6);ny=(target-yc)/ys
    means=[];residual=[];trace=[]
    with threadpool_limits(limits=1):
        for t,ix in enumerate(indices):
            features=np.c_[z[:,ix],z[:,21:]];mean=Ridge(alpha=1.).fit(features,ny[:,t])
            means.append(mean);residual.append(ny[:,t]-mean.predict(features))
        residual=np.r_[residual[0],residual[1]]
        q=[np.c_[z[:,ix],nominal] for ix in (indices[1],indices[0],indices[1])]
        covariance=JointCovariance(*q,cfg['coupling'])
        def objective(theta):
            if callback:callback()
            value,grad=covariance.objective(theta,residual)
            trace.append(dict(log_marginal_loss=value,fit_rows=len(x)))
            return value,grad
        opt=minimize(objective,covariance.initial,jac=True,bounds=covariance.bounds,method='L-BFGS-B',
            options=dict(maxiter=int(cfg['max_optimizer_iterations']),ftol=1e-8))
        alpha,B,noise=covariance.posterior(opt.x,residual)
        trace.append(dict(optimizer_success=bool(opt.success),iterations=int(opt.nit),
            termination=str(opt.message),fit_rows=len(x),objective_at_saved_parameters=float(opt.fun)))
    model=CoupledGPModel(cfg,prep,indices,means,covariance.kernels,yc,ys,alpha,B,noise,opt.x)
    settings={**cfg,'epochs':1,'parent_used':False,'fit_only_joint_marginal_likelihood':True,
        'query_labels_used_by_optimizer':False,'target_order':['Iron','Time'],
        'shared_private_covariance_nonseparable':True,'shared_order_weights_fixed':[.1,.05,.05],
        'joint_output_covariance_not_merely_shared_hyperparameters':True}
    curves=[dict(epoch=1,joint_optimizer_trace=trace,joint_parameter_vector=opt.x.tolist(),
        learned_shared_output_covariance=B.tolist(),learned_observation_covariance=noise.tolist(),
        fit_reference_rows=len(x),query_observation_correlation=False,
        evaluations_not_accepted_iterations=True)]
    return dict(model=model,prediction=model.predict(query_x),train_prediction=model.predict(x),
        selected_settings=settings,curves=curves)
