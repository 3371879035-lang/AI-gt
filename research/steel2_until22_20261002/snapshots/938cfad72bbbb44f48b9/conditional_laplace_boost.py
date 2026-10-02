"""Fit-local distributional CART boosting with analytic Laplace Fisher metric.

Architecture idea: NGBoost, https://proceedings.mlr.press/v119/duan20a.html.
This is a small explicit Laplace implementation, not the official package or
pretrained weights. Negative log likelihood fits location AND conditional scale;
inner physical Time MAE selects the median predictor. NLL is not WMAPE.
"""
import copy
import numpy as np
import torch
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits
from model_common import Preprocessor

TIME_FIELDS=('total_press_diff','upper_press_diff','lower_press_diff',
 'furnace_throat_temp','hot_air_temp','coal_rate','all_quality',
 'air_press_ratio','spout_no','coke_rate')
DEFAULTS=dict(origin='residual',gradient='natural',learn_scale=True,
              max_iterations=160,learning_rate=.05,max_depth=3,min_leaf=32)

def objective(z,mu,s):
    return float(np.mean(s+np.abs(z-mu)*np.exp(-s)))

def gradients(z,mu,s,natural=True):
    """Laplace(mu,b=exp(s)), Fisher diag(1/b**2,1)."""
    b=np.exp(s);sign=np.sign(mu-z)
    return (b*sign if natural else sign/b), 1-np.abs(mu-z)/b

def update(mu,s,tm,ts,step):
    return mu-step*tm,np.clip(s-step*ts,-4.,4.)

class ConditionalLaplaceModel:
    def __init__(self,config,prep,indices,center,scale,trees=None):
        self.config=config;self.prep=prep;self.indices=indices
        self.center=center;self.scale=scale;self.trees=trees or []

    def features(self,x):return self.prep.transform(x)[:,self.indices]

    def latent(self,x):
        z=self.features(x);mu=np.zeros(len(z));s=np.zeros(len(z))
        for mt,st,step in self.trees:
            ds=np.zeros(len(z)) if st is None else st.predict(z)
            mu,s=update(mu,s,mt.predict(z),ds,step)
        return mu,s

    def predict(self,x,parent=None):
        if parent is None or np.asarray(parent).shape!=(len(x),2) or not np.isfinite(parent).all():
            raise ValueError('Legal Nx2 parent required for unchanged Iron')
        with threadpool_limits(limits=1):
            mu,_=self.latent(x);value=self.center+self.scale*mu
            out=np.asarray(parent,float).copy()
            out[:,1]=value+parent[:,1] if self.config['origin']=='residual' else value
            return out

    def distribution(self,x,parent=None):
        out=self.predict(x,parent);_,s=self.latent(x)
        return out[:,1],self.scale*np.exp(s)

    def save(self,path):
        torch.save({**self.__dict__,'prep':self.prep.__dict__},path)

    @classmethod
    def load(cls,path):
        state=torch.load(path,map_location='cpu',weights_only=False)
        prep=Preprocessor.__new__(Preprocessor);prep.__dict__.update(state['prep'])
        state['prep']=prep;return cls(**state)

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    torch.set_num_threads(1)
    if (selection_y is None)==(selected_settings is None):raise ValueError('Inner selection OR frozen refit')
    c={**DEFAULTS,**config}
    if c['origin'] not in ('residual','direct') or c['gradient'] not in ('natural','euclidean'):
        raise ValueError('Unknown mechanism')
    if (int(c['max_iterations']),float(c['learning_rate']),int(c['max_depth']),int(c['min_leaf']))!=(160,.05,3,32):
        raise ValueError('Declared fixed budget only')
    if not isinstance(c['learn_scale'],bool):raise ValueError('Boolean scale contrast required')
    if selected_settings is not None:
        for k in DEFAULTS:
            if selected_settings[k]!=c[k]:raise ValueError('Refit mechanism changed')
        rounds=int(selected_settings['epochs'])
        if not 0<=rounds<=160:raise ValueError('Invalid inner selected rounds')
    else:rounds=160
    x,y,parent,query_x,query_parent=[np.asarray(v,float) for v in (x,y,parent,query_x,query_parent)]
    if y.shape!=(len(x),2) or parent.shape!=y.shape or query_parent.shape!=(len(query_x),2):
        raise ValueError('Invalid fit/query shapes')
    if not all(np.isfinite(v).all() for v in (y,parent,query_parent)) or len(x)<2:
        raise ValueError('Invalid current fit')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=query_parent.shape or not np.isfinite(selection_y).all():raise ValueError('Invalid inner selection')
    prep=Preprocessor(x,names,0)
    num_names=[names[i] for i in prep.num_indices]
    indices=[i for i,n in enumerate(num_names) if n in TIME_FIELDS]+list(range(21,prep.output_dim))
    target=y[:,1]-parent[:,1] if c['origin']=='residual' else y[:,1]
    center=float(np.median(target));scale=max(float(np.mean(np.abs(target-center))),1e-4)
    z=(target-center)/scale;model=ConditionalLaplaceModel(c,prep,indices,center,scale)
    features=model.features(x);mu=np.zeros(len(x));s=np.zeros(len(x))
    curves=[];best=copy.deepcopy(model);best_epoch=0;best_metric=np.inf
    with threadpool_limits(limits=1):
        for epoch in range(rounds+1):
            if callback:callback()
            if epoch:
                gm,gs=gradients(z,mu,s,c['gradient']=='natural')
                mt=DecisionTreeRegressor(max_depth=3,min_samples_leaf=32,random_state=int(seed)+epoch)
                mt.fit(features,gm);tm=mt.predict(features)
                st=None;ts=np.zeros(len(z))
                if c['learn_scale']:
                    st=DecisionTreeRegressor(max_depth=3,min_samples_leaf=32,random_state=int(seed)+epoch+10000)
                    st.fit(features,gs);ts=st.predict(features)
                before=objective(z,mu,s);step=.05;accepted=False
                for backtrack in range(24):
                    qm,qs=update(mu,s,tm,ts,step)
                    if objective(z,qm,qs)<=before+1e-12:
                        accepted=True;break
                    step*=.5
                if not accepted:step=0.;qm,qs=mu,s
                model.trees.append((mt,st,float(step)));mu,s=qm,qs
            row=dict(epoch=epoch,fit_laplace_nll=objective(z,mu,s),
                fit_time_mae=float(np.mean(np.abs((z-mu)*scale))),
                fit_scale_mean=float(np.mean(np.exp(s)*scale)),
                fit_log_scale_std=float(np.std(s)),
                line_search_fit_only=True,objective_units='standardized physical Time or physical OOF residual Laplace NLL; not WMAPE')
            if epoch:row.update(step=float(step),backtracks=int(backtrack),accepted=accepted)
            if selection_y is not None:
                prediction=model.predict(query_x,query_parent)
                metric=float(np.mean(np.abs(selection_y[:,1]-prediction[:,1])))
                row['selection_time_mae']=metric
                if metric<best_metric-1e-12:
                    best_metric=metric;best_epoch=epoch;best=copy.deepcopy(model)
            curves.append(row)
        if selection_y is not None:model=best
        else:best_epoch=rounds
        settings={**c,'epochs':best_epoch,'parent_used':True,'target_order':['Iron','Time'],
            'Iron_unchanged':True,'Fisher_metric':'Laplace location 1/b**2; log-scale 1',
            'noise_location_fit_current_fit_only':True,'inner_selection_is_physical_Time_MAE':True,
            'query_labels_used_for_fit_or_refit':False,'scale_uncertainty_not_scored_or_calibrated_to_official_receipts':True}
        return dict(model=model,prediction=model.predict(query_x,query_parent),
            train_prediction=model.predict(x,parent),curves=curves,selected_settings=settings)
