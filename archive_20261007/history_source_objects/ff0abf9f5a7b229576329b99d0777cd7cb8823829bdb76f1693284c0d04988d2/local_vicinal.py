"""Fit-only local physical midpoint supervision, matched endpoint control."""
import copy
import numpy as np
import torch
from torch import nn
# Explicit owned source; Prep has no training, data or checkpoint side effects.
from ordinal_geometry import Prep

DEFAULTS=dict(arm='midpoint',width=128,layers=3,max_epochs=180,patience=25,
              batch_size=128,lr=.001,weight_decay=.001)

def partners(x,prep):
    x=np.asarray(x,float);z=prep.transform(x)[:,:21].astype(float);out=np.arange(len(x))
    for category in np.unique(x[np.isfinite(x[:,prep.cat]),prep.cat]):
        ids=np.flatnonzero(x[:,prep.cat]==category)
        if len(ids)<2:continue
        for i in ids:
            distance=((z[ids]-z[i])**2).sum(1);distance[ids==i]=np.inf
            out[i]=ids[np.argmin(distance)]
    return out

def augment(x,y,parent,partner,midpoint,coin):
    if midpoint:
        # Field midpoint before preprocessing; nominal category preserved by
        # construction. Missing endpoints keep the anchor's missingness/value.
        other=x[partner];virtual=np.where(np.isfinite(x)&np.isfinite(other),.5*(x+other),x)
        return virtual,.5*(y+y[partner]),.5*(parent+parent[partner])
    idx=np.where(coin,partner,np.arange(len(x)))
    return x[idx].copy(),y[idx].copy(),parent[idx].copy()

class Net(nn.Module):
    def __init__(self,d,seed):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(int(seed));self.body=nn.Sequential(nn.Linear(d,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU());self.head=nn.Linear(128,1)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
    def forward(self,x):return self.head(self.body(x))[:,0]

class Model:
    def __init__(self,c,prep,scale,net):self.config=c;self.prep=prep;self.scale=scale;self.net=net
    def encoded(self,x,parent=None):return self.prep.transform(x)
    def predict(self,x,parent):
        parent=np.asarray(parent,float);out=parent.copy();self.net.eval()
        with torch.no_grad():out[:,1]+=self.scale*self.net(torch.from_numpy(self.encoded(x,parent))).numpy().astype(float)
        if not np.isfinite(out).all() or (out<=0).any():raise ValueError('Invalid physical prediction')
        return out
    def save(self,path):torch.save(dict(config=self.config,prep=self.prep.__dict__,scale=self.scale,state=self.net.state_dict()),path)
    @classmethod
    def load(cls,path):
        v=torch.load(path,map_location='cpu',weights_only=False);p=Prep.__new__(Prep);p.__dict__.update(v['prep']);n=Net(21+len(p.levels)+1,0);n.load_state_dict(v['state']);return cls(v['config'],p,v['scale'],n)

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    torch.set_num_threads(1)
    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection OR frozen refit')
    if set(config)-set(DEFAULTS):raise ValueError('Unknown config')
    c={**DEFAULTS,**config}
    if c['arm'] not in ('midpoint','endpoint') or any(c[k]!=v for k,v in DEFAULTS.items() if k!='arm'):raise ValueError('Fixed recipe')
    x,y,parent,query_x,query_parent=[np.asarray(v,float) for v in (x,y,parent,query_x,query_parent)]
    if y.shape!=(len(x),2) or parent.shape!=y.shape or query_parent.shape!=(len(query_x),2):raise ValueError('Invalid shapes')
    if not all(np.isfinite(v).all() and (v>0).all() for v in (y,parent,query_parent)):raise ValueError('Invalid labels/parent')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=query_parent.shape or not np.isfinite(selection_y).all():raise ValueError('Invalid internal labels')
    if selected_settings is not None and any(selected_settings[k]!=v for k,v in c.items()):raise ValueError('Changed frozen config')
    prep=Prep(x,names);pair=partners(x,prep);scale=max(float(np.std(y[:,1]-parent[:,1])),1e-3)
    net=Net(prep.transform(x).shape[1],seed);model=Model(c,prep,scale,net)
    opt=torch.optim.AdamW(net.parameters(),lr=c['lr'],weight_decay=c['weight_decay']);rng=np.random.default_rng(int(seed)+17)
    best=float('inf');best_epoch=0;state=copy.deepcopy(net.state_dict());curves=[]
    rounds=c['max_epochs'] if selection_y is not None else int(selected_settings['epochs'])
    if not 0<=rounds<=180:raise ValueError('Invalid frozen prefix')
    for epoch in range(rounds+1):
        if callback:callback()
        objective=None
        if epoch:
            coin=rng.integers(0,2,len(x)).astype(bool);vx,vy,vp=augment(x,y,parent,pair,c['arm']=='midpoint',coin)
            tx=torch.from_numpy(model.encoded(x));tv=torch.from_numpy(model.encoded(vx))
            ty=torch.tensor(y[:,1],dtype=torch.float32);pa=torch.tensor(parent[:,1],dtype=torch.float32)
            # Auxiliary residual consistency is an inductive regularizer,
            # not physical truth at midpoint or W07 evaluated there.
            auxiliary=torch.tensor(vy[:,1]-vp[:,1],dtype=torch.float32)
            net.train();order=rng.permutation(len(x));losses=[];empirical=[];regularizer=[]
            for start in range(0,len(x),c['batch_size']):
                idx=order[start:start+c['batch_size']];opt.zero_grad()
                endpoint=(pa[idx]+scale*net(tx[idx])-ty[idx]).abs().mean()/float(y[:,1].mean())
                constraint=(scale*net(tv[idx])-auxiliary[idx]).abs().mean()/float(y[:,1].mean())
                loss=.5*(endpoint+constraint);loss.backward();opt.step();losses.append(float(loss.detach()));empirical.append(float(endpoint.detach()));regularizer.append(float(constraint.detach()))
            objective=float(np.mean(losses))
        row=dict(epoch=epoch,fit_time_mae_min=float(np.abs(model.predict(x,parent)[:,1]-y[:,1]).mean()),combined_training_objective=objective,endpoint_empirical_physical_L1=None if not epoch else float(np.mean(empirical)),auxiliary_residual_consistency=None if not epoch else float(np.mean(regularizer)),fit_only_partner_count=int(np.sum(pair!=np.arange(len(x)))))
        if selection_y is not None:
            val=float(np.abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean());row['selection_time_mae_min']=val
            if val<best-1e-10:best=val;best_epoch=epoch;state=copy.deepcopy(net.state_dict())
        curves.append(row)
        if selection_y is not None and epoch-best_epoch>=c['patience']:break
    if selection_y is not None:net.load_state_dict(state)
    else:best_epoch=rounds
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),selected_settings={**c,'epochs':best_epoch},curves=curves,
        diagnostics=dict(time_unit='min',iron_unit='t',query_in_fit=False,parent_zero_exact=True,virtual_constraint_is_not_physical_serving_risk=True,midpoint_residual_is_declared_inductive_assumption_not_observed_truth=True,partner_selection_uses_fit_X_only=True,parent_midpoint_never_evaluated_or_claimed=True))
