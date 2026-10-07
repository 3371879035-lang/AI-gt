"""Gated source-only learned power algebra; no real-data execution at import."""
import copy
import numpy as np
import torch
from torch import nn

DEFAULTS=dict(arm='product',channels=32,max_epochs=180,patience=25,
              batch_size=128,lr=.001,weight_decay=.001)

class Prep:
    def __init__(self,x,names):
        self.names=list(names);self.cat=self.names.index('spout_no')
        if len(names)!=22 or len(set(names))!=22:raise ValueError('Official schema required')
        self.num=[i for i in range(22) if i!=self.cat]
        z=np.asarray(x,float)[:,self.num]
        self.center=np.nanmedian(np.where(np.isfinite(z),z,np.nan),axis=0)
        self.center=np.where(np.isfinite(self.center),self.center,0.)
        z=np.where(np.isfinite(z),z,self.center)
        self.scale=np.maximum(np.quantile(z,.75,axis=0)-np.quantile(z,.25,axis=0),1e-4)
        self.levels=np.unique(np.asarray(x)[:,self.cat][np.isfinite(np.asarray(x)[:,self.cat])])
    def transform(self,x):
        x=np.asarray(x,float);z=x[:,self.num];z=np.where(np.isfinite(z),z,self.center)
        # Positive feature base exp(logbase); numeric logbase is dimensionless.
        logbase=2*np.tanh((z-self.center)/self.scale/2)
        cat=np.column_stack([x[:,self.cat]==v for v in self.levels])
        unknown=~np.isin(x[:,self.cat],self.levels)
        return np.column_stack([logbase,cat,unknown]).astype('float32')

class Algebra(nn.Module):
    def __init__(self,d,arm,seed):
        super().__init__();self.arm=arm;g=torch.Generator().manual_seed(int(seed))
        self.raw=nn.Parameter(torch.randn(32,d,generator=g)*.3)
        self.head=nn.Linear(32,1);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
        self.register_buffer('channel_center',torch.zeros(32))
        self.register_buffer('channel_scale',torch.ones(32))
    def unnormalized(self,x):
        e=.5*torch.tanh(self.raw)/self.raw.shape[1]**.5
        if self.arm=='product':return torch.expm1(x@e.T)
        if self.arm=='additive':return torch.expm1(x[:,None,:]*e[None]).sum(-1)/self.raw.shape[1]**.5
        raise ValueError('Unreviewed arm')
    def normalize_from_fit(self,x):
        # Same rule in both arms: initialization-only fit-X mean/std. Frozen
        # thereafter; no minibatch, label, query or later epoch normalization.
        with torch.no_grad():
            f=self.unnormalized(x);center=f.mean(0)
            scale=(f-center).square().mean(0).sqrt().clamp_min(1e-4)
            self.channel_center.copy_(center);self.channel_scale.copy_(scale)
    def features(self,x):return (self.unnormalized(x)-self.channel_center)/self.channel_scale
    def forward(self,x):return self.head(self.features(x))[:,0]

class Model:
    def __init__(self,config,prep,scale,net):self.config=config;self.prep=prep;self.scale=scale;self.net=net
    def predict(self,x,parent):
        p=np.asarray(parent,float).copy();self.net.eval()
        with torch.no_grad():p[:,1]+=self.scale*self.net(torch.from_numpy(self.prep.transform(x))).numpy().astype(float)
        if not np.isfinite(p).all() or (p<=0).any():raise ValueError('Invalid final physical prediction')
        return p
    def save(self,path):torch.save(dict(config=self.config,prep=self.prep.__dict__,scale=self.scale,state=self.net.state_dict()),path)
    @classmethod
    def load(cls,path):
        s=torch.load(path,map_location='cpu',weights_only=False);p=Prep.__new__(Prep);p.__dict__.update(s['prep'])
        n=Algebra(21+len(p.levels)+1,s['config']['arm'],0);n.load_state_dict(s['state']);return cls(s['config'],p,s['scale'],n)

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    torch.set_num_threads(1)
    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection OR frozen refit')
    if set(config)-set(DEFAULTS):raise ValueError('Unknown configuration')
    c={**DEFAULTS,**config}
    if c['arm'] not in ('product','additive') or any(c[k]!=v for k,v in DEFAULTS.items() if k!='arm'):raise ValueError('Fixed recipe only')
    x,y,parent,query_x,query_parent=[np.asarray(v,float) for v in (x,y,parent,query_x,query_parent)]
    if y.shape!=(len(x),2) or parent.shape!=y.shape or query_parent.shape!=(len(query_x),2):raise ValueError('Shape mismatch')
    if not all(np.isfinite(v).all() for v in (y,parent,query_parent)) or (y<=0).any():raise ValueError('Invalid labels/parents')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=query_parent.shape or not np.isfinite(selection_y).all() or (selection_y<=0).any():raise ValueError('Invalid internal selection labels')
    if selected_settings is not None and any(selected_settings[k]!=v for k,v in c.items()):raise ValueError('Changed refit recipe')
    prep=Prep(x,names);tx=torch.from_numpy(prep.transform(x));scale=max(float(np.std(y[:,1]-parent[:,1])),1e-3)
    net=Algebra(tx.shape[1],c['arm'],seed);net.normalize_from_fit(tx);model=Model(c,prep,scale,net)
    target=torch.tensor(y[:,1],dtype=torch.float32);anchor=torch.tensor(parent[:,1],dtype=torch.float32)
    opt=torch.optim.AdamW(net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    rng=torch.Generator().manual_seed(int(seed)+17);best=copy.deepcopy(net.state_dict());best_epoch=0;best_loss=float('inf');curves=[]
    rounds=c['max_epochs'] if selection_y is not None else int(selected_settings['epochs'])
    if not 0<=rounds<=180:raise ValueError('Invalid frozen epoch')
    for epoch in range(rounds+1):
        if callback:callback()
        if epoch:
            net.train();order=torch.randperm(len(tx),generator=rng)
            for idx in order.split(c['batch_size']):
                opt.zero_grad();loss=(anchor[idx]+scale*net(tx[idx])-target[idx]).abs().mean()/target.mean();loss.backward();opt.step()
        row=dict(epoch=epoch,fit_time_mae=float(np.abs(model.predict(x,parent)[:,1]-y[:,1]).mean()))
        if selection_y is not None:
            val=float(np.abs(model.predict(query_x,query_parent)[:,1]-np.asarray(selection_y)[:,1]).mean());row['selection_time_mae']=val
            if val<best_loss-1e-10:best_loss=val;best_epoch=epoch;best=copy.deepcopy(net.state_dict())
        curves.append(row)
        if selection_y is not None and epoch-best_epoch>=c['patience']:break
    if selection_y is not None:net.load_state_dict(best)
    else:best_epoch=rounds
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),
                selected_settings={**c,'epochs':best_epoch},curves=curves,
                diagnostics=dict(time_unit='min',iron_unit='t',query_in_fit=False,parent_epoch0=True,
                                 teacher_or_checkpoint_loaded=False,learned_noninteger_exponents=True))
