"""Source-gated fit-only target-order geometry and fixed conditional median.
The encoder receives no pooled prediction loss. No real fit runs at import.
"""
import copy
import numpy as np
import torch
from torch import nn

DEFAULTS=dict(arm='ordinal',width=64,embedding=32,neighbors=32,
              max_epochs=80,patience=15,batch_size=128,lr=.001,weight_decay=.001)

class Prep:
    def __init__(self,x,names):
        self.names=list(names)
        if len(names)!=22 or len(set(names))!=22 or 'spout_no' not in names:raise ValueError('Official schema required')
        self.cat=names.index('spout_no');self.num=[i for i in range(22) if i!=self.cat]
        z=np.asarray(x,float)[:,self.num];z=np.where(np.isfinite(z),z,np.nan)
        self.center=np.nanmedian(z,axis=0);self.center=np.where(np.isfinite(self.center),self.center,0.)
        z=np.where(np.isfinite(z),z,self.center);self.scale=np.maximum(np.quantile(z,.75,axis=0)-np.quantile(z,.25,axis=0),1e-4)
        cat=np.asarray(x)[:,self.cat];self.levels=np.unique(cat[np.isfinite(cat)])
    def transform(self,x):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=22:raise ValueError('Expected Nx22')
        z=x[:,self.num];z=np.where(np.isfinite(z),z,self.center);z=np.clip((z-self.center)/self.scale,-8,8)
        return np.column_stack([z]+[x[:,self.cat]==v for v in self.levels]+[~np.isin(x[:,self.cat],self.levels)]).astype('float32')

class Encoder(nn.Module):
    def __init__(self,d,seed):
        super().__init__()
        # Isolated RNG avoids any dependency on unrelated process RNG state.
        with torch.random.fork_rng():
            torch.manual_seed(int(seed));self.body=nn.Sequential(nn.Linear(d,64),nn.SiLU(),nn.Linear(64,32))
    def forward(self,x):return nn.functional.normalize(self.body(x),dim=1,eps=1e-8)

def triples(target,seed):
    """Same random anchors/candidates; arm labels choose near/far partners."""
    target=np.asarray(target,float);n=len(target)
    if n<10:raise ValueError('Ten fit rows required for distinct triplets')
    rng=np.random.default_rng(int(seed)+47);out=[]
    for i in range(n):
        bank=np.delete(np.arange(n),i);candidate=rng.choice(bank,8,replace=False)
        order=np.argsort(np.abs(target[candidate]-target[i]),kind='stable')
        p=int(candidate[order[0]]);q=int(candidate[order[-1]])
        # Ties contain no target order and therefore no invented supervision.
        if abs(target[p]-target[i])+1e-10<abs(target[q]-target[i]):out.append((i,p,q))
    return np.asarray(out,dtype=np.int64).reshape(-1,3)

def triplet_loss(z,t):
    a,p,n=(z[t[:,i]] for i in range(3));dp=(a-p).square().sum(1);dn=(a-n).square().sum(1)
    return nn.functional.softplus(8*(dp-dn+.1)).mean()/8

def median_readout(q,memory,target,exclude=None):
    """Fixed k=32 nearest unit embeddings, fixed distance-temperature .2."""
    values=[];target=np.asarray(target,float)
    for start in range(0,len(q),128):
        d=np.maximum(0.,np.sum((q[start:start+128,None,:]-memory[None,:,:])**2,axis=2))
        if exclude is not None:d[np.arange(len(d)),np.asarray(exclude)[start:start+128]]=np.inf
        k=min(32,len(memory)-(1 if exclude is not None else 0));idx=np.argsort(d,axis=1,kind='stable')[:,:k]
        distance=np.take_along_axis(d,idx,axis=1)
        if not np.isfinite(distance).all():raise ValueError('No legal nonself support')
        weight=np.exp(-(distance-distance[:,0,None])/.2)
        label=target[idx];order=np.argsort(label,axis=1,kind='stable');label=np.take_along_axis(label,order,axis=1);weight=np.take_along_axis(weight,order,axis=1)
        where=(np.cumsum(weight,axis=1)<.5*weight.sum(1,keepdims=True)).sum(1)
        values.append(label[np.arange(len(label)),np.minimum(where,k-1)])
    return np.concatenate(values) if values else np.empty(0)

class Model:
    def __init__(self,c,prep,net,memory_x,memory_y,enabled=False):
        self.config=c;self.prep=prep;self.net=net;self.memory_x=memory_x;self.memory_y=memory_y;self.enabled=enabled
    def embed(self,z):
        self.net.eval()
        with torch.no_grad():return self.net(torch.from_numpy(z)).numpy().astype(float)
    def predict(self,x,parent,exclude=None):
        out=np.asarray(parent,float).copy()
        if out.shape!=(len(x),2):raise ValueError('Legal matching parent required')
        if self.enabled:
            out[:,1]=median_readout(self.embed(self.prep.transform(x)),self.embed(self.memory_x),self.memory_y,exclude)
        if not np.isfinite(out).all() or (out<=0).any():raise ValueError('Invalid physical prediction')
        return out
    def save(self,path):torch.save(dict(config=self.config,prep=self.prep.__dict__,state=self.net.state_dict(),memory_x=self.memory_x,memory_y=self.memory_y,enabled=self.enabled),path)
    @classmethod
    def load(cls,path):
        v=torch.load(path,map_location='cpu',weights_only=False);p=Prep.__new__(Prep);p.__dict__.update(v['prep']);n=Encoder(v['memory_x'].shape[1],0);n.load_state_dict(v['state'])
        return cls(v['config'],p,n,v['memory_x'],v['memory_y'],v['enabled'])

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    torch.set_num_threads(1)
    if (selection_y is None)==(selected_settings is None):raise ValueError('Inner selection OR frozen refit')
    if set(config)-set(DEFAULTS):raise ValueError('Unknown config')
    c={**DEFAULTS,**config}
    if c['arm'] not in ('ordinal','permuted','frozen') or any(c[k]!=v for k,v in DEFAULTS.items() if k!='arm'):raise ValueError('Fixed recipe only')
    x,y,parent,query_x,query_parent=[np.asarray(v,float) for v in (x,y,parent,query_x,query_parent)]
    if len(x)<10 or y.shape!=(len(x),2) or parent.shape!=y.shape or query_parent.shape!=(len(query_x),2):raise ValueError('Invalid shapes')
    if not all(np.isfinite(v).all() and (v>0).all() for v in (y,parent,query_parent)):raise ValueError('Invalid physical targets/parents')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=query_parent.shape or not np.isfinite(selection_y).all() or (selection_y<=0).any():raise ValueError('Invalid internal labels')
    if selected_settings is not None and any(selected_settings[k]!=v for k,v in c.items()):raise ValueError('Changed frozen recipe')
    prep=Prep(x,names);mx=prep.transform(x);tx=torch.from_numpy(mx);net=Encoder(mx.shape[1],seed)
    model=Model(c,prep,net,mx,y[:,1].copy());truth=y[:,1].copy()
    if c['arm']=='permuted':truth=truth[np.random.default_rng(int(seed)+7919).permutation(len(truth))]
    tri=torch.from_numpy(triples(truth,seed))
    opt=torch.optim.AdamW(net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    rounds=c['max_epochs'] if selection_y is not None else int(selected_settings['epochs'])
    if not 0<=rounds<=80:raise ValueError('Invalid frozen prefix')
    if c['arm']=='frozen' and selection_y is not None:rounds=1
    best_epoch=0;best=float('inf');state=copy.deepcopy(net.state_dict());curves=[]
    rng=torch.Generator().manual_seed(int(seed)+19)
    for epoch in range(rounds+1):
        if callback:callback()
        model.enabled=epoch>0;objective=None
        # epoch1 exposes identical random geometry; epoch2 is first update.
        if epoch>=2 and c['arm']!='frozen' and len(tri):
            net.train();losses=[]
            for ids in torch.randperm(len(tri),generator=rng).split(c['batch_size']):
                t=tri[ids];unique,inverse=torch.unique(t.flatten(),return_inverse=True)
                opt.zero_grad();z=net(tx[unique]);loss=triplet_loss(z,inverse.reshape(-1,3));loss.backward();opt.step();losses.append(float(loss.detach()))
            objective=float(np.mean(losses))
        fit=model.predict(x,parent,np.arange(len(x)))
        row=dict(epoch=epoch,triplet_objective=objective,fit_time_mae_nonself=float(np.abs(fit[:,1]-y[:,1]).mean()),triplets=len(tri),median_decoder_trained=False)
        if selection_y is not None:
            val=float(np.abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean());row['selection_time_mae_min']=val
            if val<best-1e-10:best=val;best_epoch=epoch;state=copy.deepcopy(net.state_dict())
        curves.append(row)
        if selection_y is not None and epoch-best_epoch>=c['patience']:break
    if selection_y is not None:net.load_state_dict(state);model.enabled=best_epoch>0
    else:best_epoch=rounds
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent,np.arange(len(x))),selected_settings={**c,'epochs':best_epoch},curves=curves,
                diagnostics=dict(time_unit='min',iron_unit='t',query_in_fit=False,memory_fit_only=True,fit_diagnostic_self_excluded=True,fit_diagnostic_not_honest_OOF=True,epoch0_exact_W07=True,supervision='native_Time_order_triplet_only',scalar_prediction_loss_used=False))
