"""Random-init full-field Attention and differentiable joint predictive coding.

No parent predictions enter the network. Selection labels select epochs only.
The PC state contains BOTH latent variables and the two predicted targets.
"""
from __future__ import annotations
import copy
import numpy as np
import torch
from torch import nn


def _threads():
    torch.set_num_threads(1)


class Network(nn.Module):
    def __init__(self, config):
        super().__init__()
        w=int(config['width']); d=int(config['latent_dim'])
        self.value=nn.Parameter(torch.randn(22,w)*0.05)
        self.field=nn.Parameter(torch.randn(22,w)*0.05)
        self.use_attention=bool(config.get('use_attention',True))
        if self.use_attention:
            self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(
                w,int(config['heads']),w*2,dropout=0.0,batch_first=True,
                activation='gelu'),int(config['layers']),enable_nested_tensor=False)
        else:
            self.token_mlp=nn.Sequential(nn.Linear(w,w),nn.GELU(),nn.Linear(w,w))
            self.field_projection=nn.Sequential(nn.Linear(22*w,w*2),nn.GELU(),nn.Linear(w*2,w))
        self.to_latent=nn.Sequential(nn.Linear(w,d),nn.Tanh())
        self.initial_target=nn.Linear(d,2)
        self.target_decoder=nn.Sequential(nn.Linear(d,w),nn.GELU(),nn.Linear(w,2))
        self.feature_decoder=nn.Sequential(nn.Linear(d,w),nn.GELU(),nn.Linear(w,22))
        self.config=config

    def energy(self,z,t,a,x):
        return ((z-a).square().mean(1) +
                (t-self.target_decoder(z)).square().mean(1) +
                float(self.config['reconstruction_weight'])*(self.feature_decoder(z)-x).square().mean(1))

    def forward(self,x,steps=None,training_graph=False):
        tokens=x[:,:,None]*self.value[None]+self.field[None]
        features=(self.encoder(tokens).mean(1) if self.use_attention else
                  self.field_projection(self.token_mlp(tokens).flatten(1)))
        a=self.to_latent(features)
        z=a; t=self.initial_target(a)
        if not training_graph:
            z=z.detach().requires_grad_(True); t=t.detach().requires_grad_(True); a=a.detach()
        predictions=[t]; energies=[]
        n=int(self.config['pc_steps'] if steps is None else steps)
        for _ in range(n):
            e=self.energy(z,t,a,x); energies.append(e)
            gz,gt=torch.autograd.grad(e.sum(),(z,t),create_graph=training_graph)
            z=z-float(self.config['pc_lr'])*gz
            t=t-float(self.config['pc_lr'])*gt
            predictions.append(t)
        energies.append(self.energy(z,t,a,x))
        return predictions,energies


class FullInputPC:
    def __init__(self,net,config,names,x_center,x_scale,y_center,y_scale):
        self.net=net; self.config=config; self.names=list(names)
        self.x_center=x_center; self.x_scale=x_scale
        self.y_center=y_center; self.y_scale=y_scale

    def _x(self,x):
        x=np.asarray(x,dtype=float)
        if x.ndim!=2 or x.shape[1]!=22: raise ValueError('Exactly 22 official fields required')
        return np.clip((np.where(np.isfinite(x),x,self.x_center)-self.x_center)/self.x_scale,-10,10).astype('float32')

    def predict_with_steps(self,x,parent=None,steps=None,diagnostics=False):
        _threads(); self.net.eval(); xx=self._x(x); out=[]; trace=[]
        # Fixed chunks preserve exact save/load arithmetic for identical full inputs.
        # There is no cross-row attention/statistic; alternate partitions may differ
        # by floating-point rounding and are checked with strict allclose tolerance.
        with torch.enable_grad():
            for start in range(0,len(xx),256):
                p,e=self.net(torch.from_numpy(xx[start:start+256]),steps,False)
                out.append(p[-1].detach().numpy())
                trace.append(np.stack([v.detach().numpy() for v in e],axis=1))
        pred=(np.concatenate(out) if out else np.empty((0,2),dtype=np.float32))*self.y_scale+self.y_center
        if diagnostics:
            return pred,(np.concatenate(trace).mean(axis=0).tolist() if trace else [])
        return pred

    def predict(self,x,parent=None): return self.predict_with_steps(x,parent)

    def save(self,path):
        torch.save(dict(state=self.net.state_dict(),config=self.config,names=self.names,
                        x_center=self.x_center,x_scale=self.x_scale,
                        y_center=self.y_center,y_scale=self.y_scale),path)

    @classmethod
    def load(cls,path):
        _threads(); v=torch.load(path,map_location='cpu',weights_only=False)
        net=Network(v['config']); net.load_state_dict(v.pop('state'))
        return cls(net,**v)


DEFAULTS=dict(use_attention=True,width=32,heads=4,layers=2,latent_dim=16,pc_steps=3,pc_lr=0.1,
              reconstruction_weight=0.1,energy_weight=0.01,intermediate_weight=0.3,
              lr=0.001,weight_decay=0.0001,batch_size=128,max_epochs=200,patience=25)


def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    _threads()
    if selection_y is not None and selected_settings is not None:
        raise ValueError('Refit accepts fixed settings only, never query labels')
    if selection_y is None and selected_settings is None:
        raise ValueError('Supply selection labels or fixed epoch settings')
    c={**DEFAULTS,**config}; c['pc_steps']=0 if c.get('use_pc',True) is False else int(c['pc_steps'])
    if len(names)!=22 or len(set(names))!=22: raise ValueError('22 unique field names required')
    if any(str(n).lower() in ('iron','time') for n in names): raise ValueError('Target in feature fields')
    x=np.asarray(x,dtype=float); y=np.asarray(y,dtype=float)
    if x.ndim!=2 or x.shape[1]!=22 or y.shape!=(len(x),2) or not np.isfinite(y).all():
        raise ValueError('Expected fit X[N,22], finite y[N,2] ordered Iron,Time')
    if selected_settings is not None:
        for k in DEFAULTS:
            if k in selected_settings: c[k]=selected_settings[k]
        epochs=int(selected_settings['epochs'])
    else: epochs=min(200,int(c['max_epochs']))
    if c.get('use_pc',True) is False: c['pc_steps']=0
    if epochs<1 or epochs>200: raise ValueError('Epoch count must be 1..200')
    torch.manual_seed(int(seed)); rng=np.random.default_rng(seed)
    xc=np.nanmedian(np.where(np.isfinite(x),x,np.nan),axis=0); xc=np.where(np.isfinite(xc),xc,0)
    filled=np.where(np.isfinite(x),x,xc); xs=np.maximum(np.std(filled,axis=0),1e-6)
    yc=np.median(y,axis=0); ys=np.maximum(np.abs(yc),np.maximum(np.std(y,axis=0),1e-6))
    net=Network(c); model=FullInputPC(net,c,names,xc,xs,yc,ys)
    tx=torch.from_numpy(model._x(x)); ty=torch.from_numpy(((y-yc)/ys).astype('float32'))
    opt=torch.optim.AdamW(net.parameters(),lr=float(c['lr']),weight_decay=float(c['weight_decay']))
    curves=[]; best=float('inf'); best_state=None; best_epoch=0; stale=0
    if selection_y is not None:
        selection_y=np.asarray(selection_y,dtype=float)
        if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all(): raise ValueError('Invalid selection labels')
    for epoch in range(1,epochs+1):
        if callback: callback()
        net.train(); energy_first=[]; energy_last=[]; movement=[]
        order=rng.permutation(len(x))
        for start in range(0,len(x),int(c['batch_size'])):
            ix=order[start:start+int(c['batch_size'])]; opt.zero_grad()
            ps,es=net(tx[ix],training_graph=True)
            loss=(ps[-1]-ty[ix]).abs().mean()
            if len(ps)>1: loss=loss+float(c['intermediate_weight'])*torch.stack([(p-ty[ix]).abs().mean() for p in ps[:-1]]).mean()
            # Energy decoder is coupled to the supervised final targets through unrolling.
            loss=loss+float(c['energy_weight'])*es[-1].mean()
            loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),5); opt.step()
            energy_first.extend(es[0].detach().tolist()); energy_last.extend(es[-1].detach().tolist())
            movement.extend((ps[-1]-ps[0]).detach().abs().mean(1).tolist())
        train_error=float(np.mean(np.abs(model.predict(x)-y)/ys))
        select_error=None if selection_y is None else float(np.mean(np.abs(model.predict(query_x)-selection_y)/ys))
        curves.append(dict(epoch=epoch,train_normalized_mae=train_error,selection_normalized_mae=select_error,
                           energy_initial=float(np.mean(energy_first)),energy_final=float(np.mean(energy_last)),
                           normalized_target_movement=float(np.mean(movement))))
        if selection_y is not None:
            if select_error<best:
                best=select_error; best_state=copy.deepcopy(net.state_dict()); best_epoch=epoch; stale=0
            else: stale+=1
            if stale>=int(c['patience']): break
    if best_state is not None: net.load_state_dict(best_state)
    selected={k:c[k] for k in DEFAULTS}; selected['epochs']=best_epoch if selection_y is not None else epochs
    selected['parent_used']=False; selected['target_order']=['Iron','Time']
    selected['prediction_chunk_size']=256
    selected['prediction_partition_tolerance']={'rtol':1e-6,'atol':1e-6}
    return dict(prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),
                selected_settings=selected,curves=curves,model=model)
