"""Fit-only Iron/Time factor supervision changes gradients through Time.

The ratio is an observed training-target transformation, not a causal law or
new data. Deployment retains the matched Iron parent. No query labels fit it.
"""
import copy
import numpy as np
import torch
from torch import nn
from projection_ridge_response import RidgeNet,RidgeModel,TIME_FIELDS,DEFAULTS as RIDGE_DEFAULTS
from model_common import Preprocessor,threads

DEFAULTS=dict(mechanism='joint_product',lr=.003,weight_decay=.001,
              batch_size=128,max_epochs=250,patience=35)

def make_component(x,target,prep,columns,rng,c):
    z=prep.transform(x)[:,columns];logy=np.log(target)
    center=float(np.median(logy));scale=max(float(logy.std()),1e-4)
    a=np.c_[np.ones(len(x)),z].astype(float);reg=np.eye(a.shape[1])*.5;reg[0,0]=1e-8
    trend=np.linalg.solve(a.T@a+reg,a.T@((logy-center)/scale))
    numeric_width=len(columns)-(len(prep.levels)+1)
    directions=rng.normal(size=(12,numeric_width));directions/=np.linalg.norm(directions,axis=1,keepdims=True)
    rc={**RIDGE_DEFAULTS,**{k:v for k,v in c.items() if k in RIDGE_DEFAULTS},'mechanism':'learned_projection'}
    net=RidgeNet(trend,directions,numeric_width,rc)
    return RidgeModel(net,rc,prep,columns,center,scale,directions,trend,numeric_width)

def physical(component,tx):
    return (component.center+component.scale*component.net(tx).clamp(-8,8)).exp()

def supervised_objective(time_prediction,rate_prediction,truth,time_scale,ratio_weight,mechanism):
    time_risk=(time_prediction-truth[:,1]).abs().mean()/time_scale
    if mechanism=='time_only':return time_risk
    effective_time=time_prediction.detach() if mechanism=='stop_time_gradient' else time_prediction
    iron_risk=(effective_time*rate_prediction-truth[:,0]).abs().mean()*ratio_weight/time_scale
    return time_risk+iron_risk

def pack(m):
    return dict(state=m.net.state_dict(),config=m.config,prep=m.prep.__dict__,columns=m.columns,
        center=m.center,scale=m.scale,initial_directions=m.initial_directions,
        initial_trend=m.initial_trend,numeric_width=m.numeric_width)

def restore(v):
    prep=Preprocessor.__new__(Preprocessor);prep.__dict__.update(v['prep'])
    net=RidgeNet(v['initial_trend'],v['initial_directions'],v['numeric_width'],v['config']);net.load_state_dict(v['state'])
    return RidgeModel(net,v['config'],prep,v['columns'],v['center'],v['scale'],
                      v['initial_directions'],v['initial_trend'],v['numeric_width'])

class ProductModel:
    def __init__(self,time,rate,c,ratio_weight):self.time=time;self.rate=rate;self.config=c;self.ratio_weight=ratio_weight
    def predict(self,x,parent=None):return self.time.predict(x,parent)
    def diagnostics(self,x,y,parent):
        time=self.time.predict(x,parent)[:,1];rate=self.rate.predict(x,parent)[:,1]
        return dict(Time_functions=self.time.diagnostics(x),rate_functions=self.rate.diagnostics(x),
            fit_auxiliary_Iron_MAE=float(abs(time*rate-y[:,0]).mean()),
            fit_observed_rate_MAE=float(abs(rate-y[:,0]/y[:,1]).mean()),
            rate_mean=float(rate.mean()),deployment_Iron_is_parent=True,
            auxiliary_Iron_is_training_diagnostic_not_deployed_prediction=True)
    def save(self,path):torch.save(dict(time=pack(self.time),rate=pack(self.rate),config=self.config,ratio_weight=self.ratio_weight),path)
    @classmethod
    def load(cls,path):
        threads();v=torch.load(path,map_location='cpu',weights_only=False)
        return cls(restore(v['time']),restore(v['rate']),v['config'],v['ratio_weight'])


def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    threads()
    if (selection_y is None)==(selected_settings is None):raise ValueError('Inner labels OR frozen refit')
    if set(config)-set(DEFAULTS):raise ValueError('Unregistered config')
    c={**DEFAULTS,**config}
    if selected_settings is not None:c.update({k:selected_settings[k] for k in DEFAULTS if k in selected_settings})
    if c['mechanism'] not in ('joint_product','stop_time_gradient','time_only'):raise ValueError('Unknown supervision graph')
    epochs=int(c['max_epochs'] if selected_settings is None else selected_settings['epochs'])
    if not 0<=epochs<=350:raise ValueError('Invalid epochs')
    x,y,query_x,parent,query_parent=[np.asarray(a,float) for a in (x,y,query_x,parent,query_parent)]
    if len(x)<3 or y.shape!=(len(x),2) or parent.shape!=y.shape or query_parent.shape!=(len(query_x),2):raise ValueError('Wrong shapes')
    if not all(np.isfinite(a).all() for a in (x,y,query_x,parent,query_parent)) or (y<=0).any():raise ValueError('Finite positive targets')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=query_parent.shape or not np.isfinite(selection_y).all():raise ValueError('Bad inner labels')
    torch.manual_seed(seed);rng=np.random.default_rng(seed);prep=Preprocessor(x,names,0)
    numeric=[i for i,j in enumerate(prep.num_indices) if names[j] in TIME_FIELDS];cat=list(range(21,prep.output_dim))
    time=make_component(x,y[:,1],prep,numeric+cat,rng,c)
    rate=make_component(x,y[:,0]/y[:,1],prep,list(range(prep.output_dim)),rng,c)
    ratio_weight=float(y[:,1].mean()/y[:,0].mean());time_scale=max(float(y[:,1].std()),1e-3)
    model=ProductModel(time,rate,c,ratio_weight)
    tt=torch.from_numpy(time.transform(x));rt=torch.from_numpy(rate.transform(x));ty=torch.tensor(y,dtype=torch.float32)
    tp=[p for p in time.net.parameters() if p.requires_grad];rp=[p for p in rate.net.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(tp+rp,lr=c['lr'],weight_decay=c['weight_decay'])
    initial=model.predict(x,parent);curves=[dict(epoch=0,fit_Time_MAE=float(abs(initial[:,1]-y[:,1]).mean()),
        fit_product=model.diagnostics(x,y,parent))]
    best=float('inf');best_epoch=0;stale=0;state=None
    if selection_y is not None:
        best=float(abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean())
        curves[0]['selection_Time_MAE']=best;state=(copy.deepcopy(time.net.state_dict()),copy.deepcopy(rate.net.state_dict()))
    for epoch in range(1,epochs+1):
        if callback:callback()
        time.net.train();rate.net.train();order=rng.permutation(len(x));losses=[]
        for start in range(0,len(x),c['batch_size']):
            ix=order[start:start+c['batch_size']];opt.zero_grad()
            pred=physical(time,tt[ix]);pred_rate=physical(rate,rt[ix])
            risk=supervised_objective(pred,pred_rate,ty[ix],time_scale,ratio_weight,c['mechanism'])
            penalty=.001*time.net.curvature()
            if c['mechanism']!='time_only':penalty=penalty+.001*rate.net.curvature()
            loss=risk+penalty
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite product supervision')
            loss.backward()
            # Separate clipping preserves the stop-Time versus Time-only isolation:
            # rate gradients cannot change a detached Time optimizer update.
            nn.utils.clip_grad_norm_(tp,5);nn.utils.clip_grad_norm_(rp,5);opt.step();losses.append(float(risk.detach()))
        row=dict(epoch=epoch,fit_training_risk=float(np.mean(losses)))
        if epoch==1 or epoch%10==0 or epoch==epochs:row['fit_product']=model.diagnostics(x,y,parent)
        if selection_y is not None:
            value=float(abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean());row['selection_Time_MAE']=value
            if value<best-1e-7:
                best=value;best_epoch=epoch;state=(copy.deepcopy(time.net.state_dict()),copy.deepcopy(rate.net.state_dict()));stale=0
            else:stale+=1
        curves.append(row)
        if selection_y is not None and stale>=c['patience']:break
    if state is not None:time.net.load_state_dict(state[0]);rate.net.load_state_dict(state[1])
    curves[-1]['chosen_checkpoint_product']=model.diagnostics(x,y,parent)
    settings={**c,'epochs':best_epoch if selection_y is not None else epochs,
        'fit_only_rate_target_rebuilt':True,'target_order':['Iron','Time'],
        'parent_Time_used_for_learning':False,'parent_Iron_unchanged':True,
        'Iron_used_as_fit_only_auxiliary_supervision':True,'ratio_weight_fit_means':True}
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),
                selected_settings=settings,curves=curves)
