"""Fit-bound W07 hidden geometry with physical-unit OOF Time residual inference.

Only official current-fit supervised checkpoints are reused. This is not an
external pretrained model, input-only prior, complete deep-kernel paper or PC.
The thirteen stored Time experts are a subset, not all nineteen W07 members.
"""
import copy
import numpy as np
import torch
from scipy.optimize import minimize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import WhiteKernel
from threadpoolctl import threadpool_limits
from model_common import Preprocessor
from member_objective import JointNetwork, _validate_scope, _verified
from expert_kernel import ExpertGeometryKernel
from laplace_kernel import latent_laplace_map

TIME_FIELDS=('total_press_diff','upper_press_diff','lower_press_diff',
 'furnace_throat_temp','hot_air_temp','coal_rate','all_quality',
 'air_press_ratio','spout_no','coke_rate')
DEFAULTS=dict(representation='warm',geometry='additive',inference='gaussian',
              max_optimizer_iterations=45,max_admm_iterations=200)


class FitFeatures:
    def __init__(self,config,x,query_x,names,seed):
        self.representation=config['representation'];self.names=list(names);self.seed=int(seed)
        self.checkpoints=[];self.sources=[]
        if self.representation=='warm':
            entries=config.get('warm_entries')
            if entries is None:raise ValueError('Fit-bound warm entries required')
            _validate_scope(config,entries,len(x),len(query_x))
            for entry in entries:
                _verified(entry,'checkpoint')
                self.checkpoints.append(torch.load(entry['checkpoint_path'],map_location='cpu',weights_only=True))
                self.sources.append(_verified(entry,'source').decode('utf-8-sig'))
            self.construct();groups=self.raw_groups(x)
        elif self.representation=='raw':
            self.prep=Preprocessor(x,names,0)
            fields=[names[i] for i in self.prep.num_indices]
            self.raw_indices=[i for i,n in enumerate(fields) if n in TIME_FIELDS]
            groups=self.raw_groups(x)
        else:raise ValueError('Unknown current-fit representation')
        self.centers=[g.mean(0) for g in groups]
        self.scales=[np.maximum(g.std(0),1e-4) for g in groups]
        self.group_sizes=tuple(g.shape[1] for g in groups)

    def construct(self):
        self.network=JointNetwork(self.checkpoints,self.sources,self.names,
                                  np.ones(len(self.checkpoints)),self.seed,True).eval()
        for p in self.network.parameters():p.requires_grad_(False)

    def raw_groups(self,x):
        x=np.asarray(x,float)
        if self.representation=='raw':
            z=self.prep.transform(x).astype(float)
            return [np.c_[z[:,self.raw_indices],z[:,21:]]]
        groups=[]
        with torch.no_grad():
            inputs=self.network.inputs(x);values=self.network.values(inputs).numpy()
            for i,(expert,inp) in enumerate(zip(self.network.experts,inputs)):
                h=expert.backbone(inp).reshape(len(x),-1).numpy()
                groups.append(np.c_[h,values[:,i]])
        return groups

    def transform(self,x):
        return np.concatenate([np.clip((g-c)/s,-8,8) for g,c,s in
                              zip(self.raw_groups(x),self.centers,self.scales)],axis=1)

    def export(self):
        state={k:v for k,v in self.__dict__.items() if k!='network'}
        if self.representation=='raw':state['prep']=self.prep.__dict__
        return state

    @classmethod
    def restore(cls,state):
        obj=cls.__new__(cls);obj.__dict__.update(state)
        if obj.representation=='warm':obj.construct()
        else:
            obj.prep=Preprocessor.__new__(Preprocessor);obj.prep.__dict__.update(state['prep'])
        return obj


class ExpertResidualModel:
    def __init__(self,config,features,reference,kernel,alpha,center,scale):
        self.config=config;self.features=features;self.reference=reference
        self.kernel=kernel;self.alpha=alpha;self.center=center;self.scale=scale

    def predict(self,x,parent=None):
        if parent is None or np.asarray(parent).shape!=(len(x),2) or not np.isfinite(parent).all():
            raise ValueError('Matching finite Nx2 parent required')
        with threadpool_limits(limits=1):
            delta=(self.kernel(self.features.transform(x),self.reference)@self.alpha)*self.scale+self.center
            out=np.asarray(parent,float).copy();out[:,1]+=delta
            return out

    def save(self,path):
        state={**self.__dict__,'features':self.features.export()};torch.save(state,path)

    @classmethod
    def load(cls,path):
        state=torch.load(path,map_location='cpu',weights_only=False)
        state['features']=FitFeatures.restore(state['features']);return cls(**state)


def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    torch.set_num_threads(1)
    if (selection_y is None)==(selected_settings is None):raise ValueError('Inner selection OR frozen refit')
    c={**DEFAULTS,**config}
    if selected_settings is not None:
        for key in DEFAULTS:
            if key in selected_settings:c[key]=selected_settings[key]
    if c['geometry'] not in ('additive','pooled') or c['inference'] not in ('gaussian','laplace'):
        raise ValueError('Unknown geometry/inference')
    if int(c['max_optimizer_iterations'])!=45 or int(c['max_admm_iterations'])!=200:
        raise ValueError('Fixed declared budget only')
    x,y,parent,query_x,query_parent=[np.asarray(v,float) for v in (x,y,parent,query_x,query_parent)]
    if y.shape!=(len(x),2) or parent.shape!=y.shape or query_parent.shape!=(len(query_x),2):
        raise ValueError('Invalid fit/query target/parent shape')
    if not all(np.isfinite(v).all() for v in (y,parent,query_parent)):
        raise ValueError('Invalid labels/parent')
    features=FitFeatures(c,x,query_x,names,seed)
    z=features.transform(x);residual=y[:,1]-parent[:,1]
    center=float(np.median(residual));scale=max(float(residual.std()),1e-4)
    target=(residual-center)/scale;trace=[]
    def optimizer(objective,initial,bounds):
        def fn(theta):
            if callback:callback()
            loss,grad=objective(theta,eval_gradient=True)
            trace.append(dict(log_marginal_loss=float(loss),fit_rows=len(x)))
            return loss,grad
        result=minimize(fn,initial,jac=True,bounds=bounds,method='L-BFGS-B',options=dict(maxiter=45,ftol=1e-8))
        trace.append(dict(optimizer_success=bool(result.success),iterations=int(result.nit),termination=str(result.message)))
        return result.x,result.fun
    with threadpool_limits(limits=1):
        kernel=ExpertGeometryKernel(features.group_sizes,c['geometry'])+WhiteKernel(.5,(.01,3.))
        gp=GaussianProcessRegressor(kernel=kernel,alpha=1e-6,optimizer=optimizer,normalize_y=False,random_state=seed)
        gp.fit(z,target)
        map_trace=[]
        if c['inference']=='laplace':
            alpha,map_trace=latent_laplace_map(gp.kernel_.k1(z),target,float(gp.kernel_.k2.noise_level)+1e-6,
                                             max_iterations=200,tolerance=1e-5,callback=callback)
        else:alpha=gp.alpha_.copy()
    clean={k:c[k] for k in DEFAULTS}
    model=ExpertResidualModel(clean,features,z.copy(),gp.kernel_.k1,alpha,center,scale)
    settings={**clean,'epochs':1,'parent_used':True,'target_order':['Iron','Time'],
        'warm_expert_count':len(features.checkpoints),'bodies_frozen':True,
        'current_fit_only_supervised_representation':features.representation=='warm',
        'physical_Time_OOF_residual_target':True,'query_labels_used_for_fit_or_optimizer':False,
        'Gaussian_evidence_then_MAP_not_full_Laplace_evidence':c['inference']=='laplace'}
    curves=[dict(epoch=1,fit_optimizer_trace=trace,kernel_theta=gp.kernel_.theta.tolist(),
        physical_residual_center=center,physical_residual_scale=scale,
        expert_group_sizes=list(features.group_sizes),map_trace=map_trace,
        query_labels_not_used=True,selection_labels_not_used_for_kernel_or_map=True)]
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),
                selected_settings=settings,curves=curves)
