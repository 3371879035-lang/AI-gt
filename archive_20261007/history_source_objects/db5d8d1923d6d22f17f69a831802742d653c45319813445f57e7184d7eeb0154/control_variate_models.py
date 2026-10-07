"""Training-label control variates with known spline/IMQ function classes."""
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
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


def fit_predict(config,x,y,parent,qx,qparent,names,seed,selection_y=None,selected_settings=None,callback=lambda:None):
    model=PairedComponent(config,names).fit(x,y,parent,callback)
    pred=model.predict(qx,qparent);trp=model.predict(x,parent)
    j=model.index
    row={'stage':'fixed_component_fit','train_wmape':float(np.abs(y[:,j]-trp[:,j]).sum()/np.abs(y[:,j]).sum()),
         'training_log_error_correlation':model.noise['log_error_correlation']}
    if selected_settings is None:
        row['selection_wmape']=float(np.abs(selection_y[:,j]-pred[:,j]).sum()/np.abs(selection_y[:,j]).sum())
    else:row['stage']='fixed_component_refit_no_validation'
    return {'model':model,'prediction':pred,'train_prediction':trp,'curves':[row],
            'selected_settings':{'fixed_recipe':True},'selected_iterations':0}
