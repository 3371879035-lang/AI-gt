"""Training-label control variates with known spline/IMQ function classes."""
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from scipy.linalg import block_diag,solve
from paired_noise import denoise_targets
from alternative import RobustLogSpline

UC=['air_volume','oxygen','pig','total_press_diff','consumption','fuel_rate',
    'furnace_throat_temp','hot_air_temp','all_quality','lower_press_diff','coal_rate','air_press_ratio','spout_no']


class PairedComponent:
    def __init__(self,config,names):
        self.config=dict(config);self.names=list(names);self.index=int(config.get('target_index',1))
        self.indices=[self.names.index(n) for n in UC]

    def imq(self,x,fit=False):
        z=np.asarray(x,float)[:,self.indices]
        if fit:self.scaler=StandardScaler().fit(z)
        z=self.scaler.transform(z)
        if fit:self.centers=[np.quantile(z[:,j],np.linspace(.04,.96,13)) for j in range(z.shape[1])]
        blocks=[1/np.sqrt(1+.5*(z[:,j:j+1]-self.centers[j][None,:])**2) for j in range(z.shape[1])]
        a,b=blocks[UC.index('fuel_rate')],blocks[UC.index('all_quality')]
        return np.column_stack(blocks+[(a[:,:,None]*b[:,None,:]).reshape(len(x),-1)])

    def fit(self,x,y,parent,callback):
        adjusted,self.noise=denoise_targets(y,parent,self.index,self.config.get('denoise',True))
        self.spline=RobustLogSpline({'family':'robust_log_spline','loss':'squared'},self.names)
        with threadpool_limits(limits=1):
            for _ in self.spline.fit_path(x,adjusted[:,1],iterations=0,callback=callback):pass
            if self.index==0:self.joint=Ridge(alpha=.3).fit(self.imq(x,True),np.log(adjusted))
        return self

    def predict(self,x,parent):
        p=np.asarray(parent,float).copy()
        with threadpool_limits(limits=1):
            t=self.spline.predict(x)
            if self.index==1:p[:,1]=t
            else:
                q=self.joint.predict(self.imq(x));p[:,0]=np.exp(q[:,0]-.35*q[:,1]+.35*np.log(t))
        if not np.isfinite(p).all() or (p<=0).any():raise FloatingPointError('Invalid paired component output')
        return p

    def transform_manifest(self):
        return {'config':self.config,'noise_transform':self.noise,
                'basis':'Historical PSplineTime; Iron uses historical IMQJoint plus .35 log-Time coupling',
                'historical_implementation':'data/parent_source/work/v20y_final_20260926/v16_pipeline.py',
                'query_boundary':'Observed x and inherited parent only; no query labels or residuals',
                'all_parameters_and_transforms_fit_scope':'Current fit rows only'}


class ConditionalComponent(PairedComponent):
    """Learn cross-target coupling from an honest predicted input, not labels."""
    def fit(self,x,y,parent,callback):
        self.noise={'label_transformation':False};callback()
        self.spline=RobustLogSpline({'family':'robust_log_spline','loss':'squared'},self.names)
        with threadpool_limits(limits=1):
            if self.index==1:
                design=self.spline._design(x,True);penalty=self.spline.penalty
            else:
                raw=self.imq(x,True);self.design_mean=raw.mean(0)
                design=raw-self.design_mean;penalty=.3*np.eye(design.shape[1])
            self.context_mean=float(np.log(parent[:,1-self.index]).mean())
            self.context_scale=max(float(np.log(parent[:,1-self.index]).std()),1e-6)
            context=(np.log(parent[:,1-self.index])-self.context_mean)/self.context_scale
            if not self.config.get('context_enabled',True):context=np.zeros_like(context)
            augmented=np.column_stack([design,context])
            target=np.log(y[:,self.index]);self.target_mean=float(target.mean())
            # One extra coefficient, on the same .3 ridge scale as the known
            # IMQ branch. No coefficient, width or penalty sweep is performed.
            regularizer=block_diag(penalty,np.array([[.3]]))
            self.coefficients=solve(augmented.T@augmented+regularizer,
                augmented.T@(target-self.target_mean),assume_a='pos',check_finite=False)
        return self

    def predict(self,x,parent):
        with threadpool_limits(limits=1):
            design=self.spline._design(x) if self.index==1 else self.imq(x)-self.design_mean
            context=(np.log(parent[:,1-self.index])-self.context_mean)/self.context_scale
            if not self.config.get('context_enabled',True):context=np.zeros_like(context)
            out=np.asarray(parent,float).copy()
            out[:,self.index]=np.exp(self.target_mean+np.column_stack([design,context])@self.coefficients)
        if not np.isfinite(out).all() or (out<=0).any():raise FloatingPointError('Invalid conditional component output')
        return out

    def transform_manifest(self):
        return {'config':self.config,'basis':'Original Time spline or Iron IMQ; one learned cross-target prediction coefficient',
            'context_mean':self.context_mean,'context_scale':self.context_scale,
            'learned_coupling_standardized':float(self.coefficients[-1]),
            'context_enabled':bool(self.config.get('context_enabled',True)),
            'fit_scope':'Original current-fit labels, honest OOF other-target predictions and current-fit transforms only',
            'query_boundary':'Other target prediction only; no other-target truth or label denoising'}


def fit_predict(config,x,y,parent,qx,qparent,names,seed,selection_y=None,selected_settings=None,callback=lambda:None):
    cls=ConditionalComponent if config['family']=='conditional_component' else PairedComponent
    model=cls(config,names).fit(x,y,parent,callback)
    pred=model.predict(qx,qparent);trp=model.predict(x,parent)
    j=model.index
    row={'stage':'fixed_component_fit','train_wmape':float(np.abs(y[:,j]-trp[:,j]).sum()/np.abs(y[:,j]).sum()),
         'training_log_error_correlation':model.noise.get('log_error_correlation')}
    if selected_settings is None:
        row['selection_wmape']=float(np.abs(selection_y[:,j]-pred[:,j]).sum()/np.abs(selection_y[:,j]).sum())
    else:row['stage']='fixed_component_refit_no_validation'
    return {'model':model,'prediction':pred,'train_prediction':trp,'curves':[row],
            'selected_settings':{'fixed_recipe':True},'selected_iterations':0}
