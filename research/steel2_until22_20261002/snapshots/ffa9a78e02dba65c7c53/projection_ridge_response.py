"""Smooth response functions on learned input projections, fit-local and scratch.

Projection pursuit motivates the ridge-function class only. This is a custom
joint-gradient physical-L1 estimator, not Friedman's sequential smoother.
"""
import copy
import numpy as np
import torch
from torch import nn
from model_common import Preprocessor,threads

TIME_FIELDS=('total_press_diff','upper_press_diff','lower_press_diff',
 'furnace_throat_temp','hot_air_temp','coal_rate','all_quality',
 'air_press_ratio','spout_no','coke_rate')
DEFAULTS=dict(mechanism='learned_projection',ridges=12,curvature=.001,
              lr=.003,weight_decay=.001,batch_size=128,max_epochs=250,patience=35)


class RidgeNet(nn.Module):
    def __init__(self,trend,directions,numeric_width,c):
        super().__init__();self.c=c;self.numeric_width=numeric_width
        self.trend=nn.Parameter(torch.tensor(trend,dtype=torch.float32))
        self.directions=nn.Parameter(torch.tensor(directions,dtype=torch.float32))
        if c['mechanism']=='additive_axes':
            with torch.no_grad():
                self.directions.zero_()
                for i in range(c['ridges']):self.directions[i,i%numeric_width]=1
        if c['mechanism'] in ('fixed_projection','additive_axes'):
            self.directions.requires_grad_(False)
        elif c['mechanism'] not in ('learned_projection','no_curvature'):
            raise ValueError('Unknown projection mechanism')
        self.coefficients=nn.Parameter(torch.zeros(c['ridges'],13))
        self.register_buffer('knots',torch.linspace(-3.6,3.6,13))
    def unit_directions(self):
        return self.directions/self.directions.norm(dim=1,keepdim=True).clamp_min(1e-6)
    def ridge_values(self,x):
        projected=x[:,:self.numeric_width]@self.unit_directions().T
        basis=torch.exp(-.5*((projected[:,:,None]-self.knots)/.6)**2)
        return (basis*self.coefficients).sum(-1)
    def forward(self,x):
        return self.trend[0]+x@self.trend[1:]+self.ridge_values(x).sum(1)/np.sqrt(self.c['ridges'])
    def curvature(self):
        second=self.coefficients[:,2:]-2*self.coefficients[:,1:-1]+self.coefficients[:,:-2]
        return second.square().mean()


class RidgeModel:
    def __init__(self,net,c,prep,columns,center,scale,initial_directions,initial_trend,numeric_width):
        self.net=net;self.config=c;self.prep=prep;self.columns=columns;self.center=center;self.scale=scale
        self.initial_directions=initial_directions;self.initial_trend=initial_trend;self.numeric_width=numeric_width
    def transform(self,x):return self.prep.transform(x)[:,self.columns]
    def predict(self,x,parent=None):
        if parent is None or np.asarray(parent).shape!=(len(x),2) or not np.isfinite(parent).all():
            raise ValueError('Matching finite Iron parent required')
        threads();self.net.eval()
        with torch.no_grad():z=self.net(torch.from_numpy(self.transform(x))).numpy()
        out=np.asarray(parent,float).copy();out[:,1]=np.exp(self.center+self.scale*np.clip(z,-8,8));return out
    def diagnostics(self,x):
        self.net.eval();tx=torch.from_numpy(self.transform(x))
        with torch.no_grad():
            initial=torch.tensor(self.initial_directions,dtype=torch.float32)
            initial=initial/initial.norm(dim=1,keepdim=True).clamp_min(1e-6)
            d=self.net.unit_directions();values=self.net.ridge_values(tx)
            return dict(mean_projection_motion=float((d-initial).abs().mean()),
                direction_gram_off_diagonal_mean=float((d@d.T-torch.eye(len(d))).abs().mean()),
                numeric_direction_load=d.abs().mean(0).tolist(),
                ridge_function_std=values.std(0).tolist(),
                curvature=float(self.net.curvature()),
                coefficient_norm=float(self.net.coefficients.norm()),
                log_function_correction_mae=float(values.sum(1).abs().mean()/np.sqrt(self.config['ridges'])),
                linear_trend_motion=float((self.net.trend-torch.tensor(self.initial_trend,dtype=torch.float32)).abs().mean()))
    def save(self,path):
        torch.save(dict(state=self.net.state_dict(),config=self.config,prep=self.prep.__dict__,columns=self.columns,
            center=self.center,scale=self.scale,initial_directions=self.initial_directions,
            initial_trend=self.initial_trend,numeric_width=self.numeric_width),path)
    @classmethod
    def load(cls,path):
        threads();v=torch.load(path,map_location='cpu',weights_only=False)
        prep=Preprocessor.__new__(Preprocessor);prep.__dict__.update(v['prep'])
        net=RidgeNet(v['initial_trend'],v['initial_directions'],v['numeric_width'],v['config'])
        net.load_state_dict(v['state'])
        return cls(net,v['config'],prep,v['columns'],v['center'],v['scale'],
                   v['initial_directions'],v['initial_trend'],v['numeric_width'])


def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    threads()
    if (selection_y is None)==(selected_settings is None):raise ValueError('Inner selection OR fixed refit')
    if set(config)-set(DEFAULTS):raise ValueError('Unregistered configuration')
    c={**DEFAULTS,**config}
    if selected_settings is not None:c.update({k:selected_settings[k] for k in DEFAULTS if k in selected_settings})
    if c['ridges']!=12 or c['curvature']!=.001:raise ValueError('Declared structural budget only')
    epochs=int(c['max_epochs'] if selected_settings is None else selected_settings['epochs'])
    if not 0<=epochs<=350:raise ValueError('Invalid epoch budget')
    x,y,query_x,parent,query_parent=[np.asarray(a,float) for a in (x,y,query_x,parent,query_parent)]
    if len(x)<3 or y.shape!=(len(x),2) or parent.shape!=y.shape or query_parent.shape!=(len(query_x),2):
        raise ValueError('Fit and query shapes')
    if not all(np.isfinite(a).all() for a in (x,y,query_x,parent,query_parent)) or (y<=0).any():
        raise ValueError('Finite inputs and positive targets required')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=query_parent.shape or not np.isfinite(selection_y).all():raise ValueError('Bad inner labels')
    torch.manual_seed(seed);rng=np.random.default_rng(seed);prep=Preprocessor(x,names,0)
    numeric=[i for i,j in enumerate(prep.num_indices) if names[j] in TIME_FIELDS]
    columns=numeric+list(range(21,prep.output_dim));z=prep.transform(x)[:,columns]
    logy=np.log(y[:,1]);center=float(np.median(logy));scale=max(float(logy.std()),1e-4)
    design=np.c_[np.ones(len(x)),z].astype(float);reg=np.eye(design.shape[1])*.5;reg[0,0]=1e-8
    trend=np.linalg.solve(design.T@design+reg,design.T@((logy-center)/scale))
    directions=rng.normal(size=(c['ridges'],len(numeric)))
    directions/=np.linalg.norm(directions,axis=1,keepdims=True)
    net=RidgeNet(trend,directions,len(numeric),c)
    # Initial reference is the actual selected geometry, including axes control.
    actual_initial=net.unit_directions().detach().numpy().copy()
    model=RidgeModel(net,c,prep,columns,center,scale,actual_initial,trend,len(numeric))
    tx=torch.from_numpy(z);ty=torch.tensor(y[:,1],dtype=torch.float32);physical_scale=max(float(y[:,1].std()),1e-3)
    parameters=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(parameters,lr=c['lr'],weight_decay=c['weight_decay'])
    state=copy.deepcopy(net.state_dict()) if selection_y is not None else None
    best=float('inf');best_epoch=0;stale=0
    initial=model.predict(x,parent)
    curves=[dict(epoch=0,training_normalized_physical_L1=float(abs(initial[:,1]-y[:,1]).mean()/physical_scale),
                 fit_ridge_functions=model.diagnostics(x))]
    if selection_y is not None:
        best=float(abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean());curves[0]['selection_Time_MAE']=best
    for epoch in range(1,epochs+1):
        if callback:callback()
        net.train();order=rng.permutation(len(x));losses=[];penalties=[]
        for start in range(0,len(x),c['batch_size']):
            ix=order[start:start+c['batch_size']];opt.zero_grad()
            pred=(center+scale*net(tx[ix]).clamp(-8,8)).exp()
            risk=(pred-ty[ix]).abs().mean()/physical_scale
            penalty=net.curvature()*(0 if c['mechanism']=='no_curvature' else c['curvature'])
            loss=risk+penalty
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite ridge fit')
            loss.backward();nn.utils.clip_grad_norm_(parameters,5);opt.step()
            losses.append(float(risk.detach()));penalties.append(float(penalty.detach()))
        row=dict(epoch=epoch,training_normalized_physical_L1=float(np.mean(losses)),curvature_penalty=float(np.mean(penalties)))
        if epoch==1 or epoch%10==0 or epoch==epochs:row['fit_ridge_functions']=model.diagnostics(x)
        if selection_y is not None:
            value=float(abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean());row['selection_Time_MAE']=value
            if value<best-1e-7:best=value;best_epoch=epoch;state=copy.deepcopy(net.state_dict());stale=0
            else:stale+=1
        curves.append(row)
        if selection_y is not None and stale>=c['patience']:break
    if state is not None:net.load_state_dict(state)
    curves[-1]['chosen_checkpoint_functions']=model.diagnostics(x)
    settings={**c,'epochs':best_epoch if selection_y is not None else epochs,'fit_only_projection_trend_rebuilt':True,
              'target_order':['Iron','Time'],'parent_Time_used_for_learning':False,'parent_Iron_unchanged':True}
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),
                selected_settings=settings,curves=curves)
