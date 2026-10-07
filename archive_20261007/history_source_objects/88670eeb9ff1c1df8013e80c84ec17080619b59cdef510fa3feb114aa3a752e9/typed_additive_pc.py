"""Random-init full-field Attention and differentiable joint predictive coding.

Read-only feedback: E102 minus E106 score differences on dev0/1/2 were
+0.12897/-0.05743/+0.06981; E102 same-checkpoint K3 improves K0 on all
three folds, while E102 still trails W07. Thus PC is useful in some evidence,
not a demonstrated winner. This new representation keeps independent main
effects and nominal spout categories, restricts Attention to named physical
groups with sparse gates, and deletes full-input reconstruction. Group choices
are a preregistered engineering hypothesis, not confirmed physical causality.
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
    """Additive numeric/categorical effects plus group-sparse target-supervised PC."""
    def __init__(self, config):
        super().__init__(); self.config=config
        w=int(config['width']); d=int(config['latent_dim']); self.spout=int(config['spout_index'])
        self.numeric=[i for i in range(22) if i!=self.spout]
        self.main_coeff=nn.Parameter(torch.zeros(21,3,2))
        self.main_bias=nn.Parameter(torch.zeros(2))
        self.category_main=nn.Embedding(int(config['category_count']),2)
        nn.init.zeros_(self.category_main.weight)
        self.value=nn.Parameter(torch.randn(22,w)*.05)
        self.field=nn.Parameter(torch.randn(22,w)*.05)
        self.category_token=nn.Embedding(int(config['category_count']),w)
        self.attention=nn.MultiheadAttention(w,int(config['heads']),dropout=0,batch_first=True)
        self.interaction_gate=nn.Parameter(torch.full((22,),-2.0))
        self.to_latent=nn.Sequential(nn.Linear(22*w,d),nn.Tanh())
        self.initial_target=nn.Linear(d,2)
        self.target_decoder=nn.Sequential(nn.Linear(d,w),nn.GELU(),nn.Linear(w,2))
        # Fixed named physical groups, no sample/label-derived topology or full pair graph.
        groups=[['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp','humidity','air_speed'],
                ['furnace_top_press','upper_press_diff','lower_press_diff','total_press_diff','air_press_ratio'],
                ['coal_rate','gas_rate','pig','all_quality','consumption','fuel_rate','coke_rate','spout_no'],
                ['furnace_top_temp_avg','furnace_throat_temp','hot_air_temp']]
        names=config['field_names']; allowed=torch.eye(22,dtype=torch.bool)
        for group in groups:
            ix=[names.index(n) for n in group if n in names]
            for i in ix:
                for j in ix: allowed[i,j]=True
        self.register_buffer('attention_mask',~allowed)

    def main_effect(self,x):
        v=x[:,self.numeric]; basis=torch.stack((v,torch.tanh(v),v.square()/(1+v.square())),dim=2)
        return torch.einsum('nfk,fkt->nt',basis,self.main_coeff)+self.main_bias+self.category_main(x[:,self.spout].long())

    def energy(self,z,t,a,base):
        return (z-a).square().mean(1)+(t-base-self.target_decoder(z)).square().mean(1)

    def forward(self,x,steps=None,training_graph=False):
        base=self.main_effect(x)
        tokens=x[:,:,None]*self.value[None]+self.field[None]
        # Nominal categories never enter numerical distance or ordinal main effects.
        tokens=tokens.clone(); tokens[:,self.spout]=self.category_token(x[:,self.spout].long())+self.field[self.spout]
        mixed=self.attention(tokens,tokens,tokens,attn_mask=self.attention_mask,need_weights=False)[0]
        a=self.to_latent((mixed*torch.sigmoid(self.interaction_gate)[None,:,None]).flatten(1))
        z=a; t=base+self.initial_target(a)
        if not training_graph:
            z=z.detach().requires_grad_(True); t=t.detach().requires_grad_(True); a=a.detach(); base=base.detach()
        predictions=[t]; energies=[]
        n=int(self.config['pc_steps'] if steps is None else steps)
        for _ in range(n):
            e=self.energy(z,t,a,base); energies.append(e)
            gz,gt=torch.autograd.grad(e.sum(),(z,t),create_graph=training_graph)
            z=z-float(self.config['pc_lr'])*gz; t=t-float(self.config['pc_lr'])*gt
            predictions.append(t)
        energies.append(self.energy(z,t,a,base))
        return predictions,energies


class TypedAdditivePC:
    def __init__(self,net,config,names,x_center,x_scale,y_center,y_scale):
        self.net=net; self.config=config; self.names=list(names)
        self.x_center=x_center; self.x_scale=x_scale
        self.y_center=y_center; self.y_scale=y_scale

    def _x(self,x):
        x=np.asarray(x,dtype=float)
        if x.ndim!=2 or x.shape[1]!=22: raise ValueError('Exactly 22 official fields required')
        out=np.clip((np.where(np.isfinite(x),x,self.x_center)-self.x_center)/self.x_scale,-10,10).astype('float32')
        i=int(self.config['spout_index']); mapping={float(v):k+1 for k,v in enumerate(self.config['spout_categories'])}
        out[:,i]=[mapping.get(float(v),0) if np.isfinite(v) else 0 for v in x[:,i]]
        return out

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


DEFAULTS=dict(width=24,heads=4,latent_dim=12,pc_steps=3,pc_lr=0.1,
              energy_weight=0.01,intermediate_weight=0.3,sparsity_weight=0.002,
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
    if 'spout_no' not in names: raise ValueError('Official nominal field spout_no required')
    c['spout_index']=names.index('spout_no'); c['field_names']=list(names)
    c['spout_categories']=np.unique(x[np.isfinite(x[:,c['spout_index']]),c['spout_index']]).tolist()
    c['category_count']=len(c['spout_categories'])+1
    torch.manual_seed(int(seed)); rng=np.random.default_rng(seed)
    xc=np.nanmedian(np.where(np.isfinite(x),x,np.nan),axis=0); xc=np.where(np.isfinite(xc),xc,0)
    filled=np.where(np.isfinite(x),x,xc); xs=np.maximum(np.std(filled,axis=0),1e-6)
    yc=np.median(y,axis=0); ys=np.maximum(np.abs(yc),np.maximum(np.std(y,axis=0),1e-6))
    net=Network(c); model=TypedAdditivePC(net,c,names,xc,xs,yc,ys)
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
            loss=loss+float(c['energy_weight'])*es[-1].mean()+float(c['sparsity_weight'])*torch.sigmoid(net.interaction_gate).mean()
            loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),5); opt.step()
            energy_first.extend(es[0].detach().tolist()); energy_last.extend(es[-1].detach().tolist())
            movement.extend((ps[-1]-ps[0]).detach().abs().mean(1).tolist())
        train_error=float(np.mean(np.abs(model.predict(x)-y)/ys))
        select_error=None if selection_y is None else float(np.mean(np.abs(model.predict(query_x)-selection_y)/ys))
        curves.append(dict(epoch=epoch,train_normalized_mae=train_error,selection_normalized_mae=select_error,
                           energy_initial=float(np.mean(energy_first)),energy_final=float(np.mean(energy_last)),
                           normalized_target_movement=float(np.mean(movement)),interaction_gate_mean=float(torch.sigmoid(net.interaction_gate).detach().mean())))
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
