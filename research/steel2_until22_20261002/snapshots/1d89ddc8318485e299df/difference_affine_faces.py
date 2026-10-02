"""Learned max-affine differences: hard geometric response rules, from scratch.

Uses maxout's max-of-affines idea, but not the original dropout classifier.
Fit-local log-linear initialization plus learned positive and negative faces.
"""
import copy
import numpy as np
import torch
from torch import nn
from model_common import Preprocessor,threads

TIME_FIELDS=('total_press_diff','upper_press_diff','lower_press_diff',
 'furnace_throat_temp','hot_air_temp','coal_rate','all_quality',
 'air_press_ratio','spout_no','coke_rate')
DEFAULTS=dict(mechanism='learned_faces',faces=32,lr=.003,weight_decay=.01,
              batch_size=128,max_epochs=220,patience=30)


class FaceNet(nn.Module):
    def __init__(self,trend,centers,c):
        super().__init__();self.c=c;d=centers.shape[1];self.factor=np.sqrt(d)
        self.trend=nn.Parameter(torch.tensor(trend,dtype=torch.float32))
        weight=torch.tensor(2*centers,dtype=torch.float32)
        bias=torch.tensor(-(centers**2).sum(1),dtype=torch.float32)
        self.positive_weight=nn.Parameter(weight.clone());self.negative_weight=nn.Parameter(weight.clone())
        self.positive_bias=nn.Parameter(bias.clone());self.negative_bias=nn.Parameter(bias.clone())
        if c['mechanism']=='frozen_orientation':
            self.positive_weight.requires_grad_(False);self.negative_weight.requires_grad_(False)
        elif c['mechanism']=='positive_updates':
            self.negative_weight.requires_grad_(False);self.negative_bias.requires_grad_(False)
        elif c['mechanism']=='linear_only':
            for p in (self.positive_weight,self.negative_weight,self.positive_bias,self.negative_bias):p.requires_grad_(False)
        elif c['mechanism']!='learned_faces':raise ValueError('Unknown mechanism')
    def values(self,x):
        p=x@self.positive_weight.T+self.positive_bias
        n=x@self.negative_weight.T+self.negative_bias
        return p,n
    def forward(self,x):
        trend=self.trend[0]+x@self.trend[1:]
        if self.c['mechanism']=='linear_only':return trend
        p,n=self.values(x)
        return trend+(p.max(1).values-n.max(1).values)/self.factor


class FaceModel:
    def __init__(self,net,c,prep,columns,center,scale,initial_centers,initial_trend):
        self.net=net;self.config=c;self.prep=prep;self.columns=columns;self.center=center;self.scale=scale
        self.initial_centers=initial_centers;self.initial_trend=initial_trend
    def transform(self,x):return self.prep.transform(x)[:,self.columns]
    def predict(self,x,parent=None):
        if parent is None or np.asarray(parent).shape!=(len(x),2):raise ValueError('Matching Iron parent required')
        threads();self.net.eval()
        with torch.no_grad():z=self.net(torch.from_numpy(self.transform(x))).numpy()
        p=np.asarray(parent,float).copy();p[:,1]=np.exp(self.center+self.scale*np.clip(z,-8,8));return p
    def diagnostics(self,x):
        tx=torch.from_numpy(self.transform(x));self.net.eval()
        with torch.no_grad():
            p,n=self.net.values(tx);ref=2*torch.tensor(self.initial_centers,dtype=torch.float32)
            return dict(positive_winner_counts=torch.bincount(p.argmax(1),minlength=self.config['faces']).tolist(),
                negative_winner_counts=torch.bincount(n.argmax(1),minlength=self.config['faces']).tolist(),
                positive_direction_motion=float((self.net.positive_weight-ref).abs().mean()),
                negative_direction_motion=float((self.net.negative_weight-ref).abs().mean()),
                mean_face_difference=float((p.max(1).values-n.max(1).values).abs().mean()),
                linear_trend_motion=float((self.net.trend-torch.tensor(self.initial_trend,dtype=torch.float32)).abs().mean()))
    def save(self,path):
        torch.save(dict(state=self.net.state_dict(),config=self.config,prep=self.prep.__dict__,columns=self.columns,
            center=self.center,scale=self.scale,initial_centers=self.initial_centers,initial_trend=self.initial_trend),path)
    @classmethod
    def load(cls,path):
        threads();v=torch.load(path,map_location='cpu',weights_only=False)
        prep=Preprocessor.__new__(Preprocessor);prep.__dict__.update(v['prep'])
        net=FaceNet(v['initial_trend'],v['initial_centers'],v['config']);net.load_state_dict(v['state'])
        return cls(net,v['config'],prep,v['columns'],v['center'],v['scale'],v['initial_centers'],v['initial_trend'])


def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    threads()
    if (selection_y is None)==(selected_settings is None):raise ValueError('Inner selection OR fixed refit only')
    if set(config)-set(DEFAULTS):raise ValueError('Unregistered config')
    c={**DEFAULTS,**config}
    if selected_settings is not None:c.update({k:selected_settings[k] for k in DEFAULTS if k in selected_settings})
    if c['faces']!=32:raise ValueError('Fixed structural budget')
    epochs=int(c['max_epochs'] if selected_settings is None else selected_settings['epochs'])
    if not 0<=epochs<=350:raise ValueError('Invalid epoch budget')
    x=np.asarray(x,float);y=np.asarray(y,float)
    if len(x)<3 or y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any():raise ValueError('Bad fit targets')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all():raise ValueError('Bad inner labels')
    torch.manual_seed(seed);rng=np.random.default_rng(seed);prep=Preprocessor(x,names,0)
    numeric=[i for i,j in enumerate(prep.num_indices) if names[j] in TIME_FIELDS]
    columns=numeric+list(range(21,prep.output_dim));z=prep.transform(x)[:,columns]
    logy=np.log(y[:,1]);center=float(np.median(logy));scale=max(float(logy.std()),1e-4)
    a=np.c_[np.ones(len(x)),z].astype(float);regularizer=np.eye(a.shape[1])*.5;regularizer[0,0]=1e-8
    trend=np.linalg.solve(a.T@a+regularizer,a.T@((logy-center)/scale))
    centers=z[rng.choice(len(x),32,replace=len(x)<32)].copy()
    net=FaceNet(trend,centers,c);model=FaceModel(net,c,prep,columns,center,scale,centers,trend)
    tx=torch.from_numpy(z);ty=torch.tensor(y[:,1],dtype=torch.float32);physical_scale=max(float(y[:,1].std()),1e-3)
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=c['lr'],weight_decay=c['weight_decay'])
    state=copy.deepcopy(net.state_dict()) if selection_y is not None else None
    best=float('inf');best_epoch=0;stale=0
    initial=model.predict(x,parent)
    curves=[dict(epoch=0,training_normalized_physical_L1=float(np.abs(initial[:,1]-y[:,1]).mean()/physical_scale),fit_geometry=model.diagnostics(x))]
    if selection_y is not None:
        best=float(np.abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean())
        curves[0]['selection_Time_MAE']=best
    for epoch in range(1,epochs+1):
        if callback:callback()
        net.train();order=rng.permutation(len(x));losses=[]
        for start in range(0,len(x),c['batch_size']):
            ix=order[start:start+c['batch_size']];opt.zero_grad()
            pred=(center+scale*net(tx[ix]).clamp(-8,8)).exp()
            loss=(pred-ty[ix]).abs().mean()/physical_scale
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite face fit')
            loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();losses.append(float(loss.detach()))
        row=dict(epoch=epoch,training_normalized_physical_L1=float(np.mean(losses)))
        if epoch==1 or epoch%10==0 or epoch==epochs:row['fit_geometry']=model.diagnostics(x)
        if selection_y is not None:
            pred=model.predict(query_x,query_parent);valid=float(np.abs(pred[:,1]-selection_y[:,1]).mean());row['selection_Time_MAE']=valid
            if valid<best-1e-7:best=valid;best_epoch=epoch;state=copy.deepcopy(net.state_dict());stale=0
            else:stale+=1
        curves.append(row)
        if selection_y is not None and stale>=c['patience']:break
    if state is not None:net.load_state_dict(state)
    curves[-1]['chosen_checkpoint_geometry']=model.diagnostics(x)
    settings={**c,'epochs':best_epoch if selection_y is not None else epochs,'fit_only_trend_and_centers_rebuilt':True,
              'target_order':['Iron','Time'],'parent_Time_used_for_learning':False,'parent_Iron_unchanged':True}
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),
                selected_settings=settings,curves=curves)
