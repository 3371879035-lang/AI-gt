"""Independent sparse additive/log-exponential feature interactions, trained on official FIT."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import hashlib
import numpy as np
import torch
from torch import nn
from common import metric
torch.set_num_threads(1)
DTYPE=torch.float32

def state_hash(state):
    h=hashlib.sha256()
    for name,v in sorted(state.items()):h.update(name.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()

class Preprocessor:
    def fit(self,x):
        a=np.asarray(x,float)
        if a.ndim!=2 or a.shape[1]!=24 or not np.isfinite(a[:,:22]).all():raise ValueError('Official raw22')
        self.center=a[:,:21].mean(0);self.scale=np.maximum(a[:,:21].std(0),1e-8);self.categories=np.unique(a[:,21]);return self
    def transform(self,x):
        a=np.asarray(x,float)
        if a.ndim!=2 or a.shape[1]!=24 or not np.isfinite(a[:,:22]).all():raise ValueError('Official raw22')
        z=torch.tensor((a[:,:21]-self.center)/self.scale,dtype=DTYPE)
        codes=np.full(len(a),len(self.categories),dtype=int)
        for i,c in enumerate(self.categories):codes[a[:,21]==c]=i
        return z,torch.nn.functional.one_hot(torch.tensor(codes),len(self.categories)+1).to(DTYPE)
    def digest(self):return hashlib.sha256(self.center.tobytes()+self.scale.tobytes()+self.categories.tobytes()).hexdigest()

def sparse_weights(logits,k=3):
    indices=logits.topk(min(k,logits.shape[-1]),dim=-1).indices
    keep=torch.zeros_like(logits,dtype=torch.bool).scatter_(-1,indices,True)
    return logits.masked_fill(~keep,-torch.inf).softmax(-1),indices

def arithmetic_reduce(weights,value,product=False):
    # Fixed local bound, never a min/max over other query rows.
    aggregate=weights@value
    return aggregate.clamp(-12,12).exp() if product else aggregate

class Stream(nn.Module):
    def __init__(self):
        super().__init__();self.prompt=nn.Parameter(torch.randn(22,32)*.02)
        self.q=nn.Linear(32,32);self.k=nn.Linear(32,32);self.v=nn.Linear(32,32);self.out=nn.Linear(32,32)
    def forward(self,x,prompt=False,product=False):
        memory=torch.log1p(torch.relu(x)) if product else x
        q=self.q(self.prompt[None].expand(len(x),-1,-1) if prompt else memory)
        k,v=self.k(memory),self.v(memory)
        def heads(t):return t.reshape(len(x),22,4,8).transpose(1,2)
        q,k,v=map(heads,(q,k,v));weights,indices=sparse_weights(q@k.transpose(-1,-2)/np.sqrt(8),3)
        aggregate=weights@v;value=arithmetic_reduce(weights,v,product)
        saturation=float((aggregate.detach().abs()>12).float().mean()) if product else 0.
        entropy=float(-(weights*weights.clamp_min(1e-12).log()).sum(-1).detach().mean())
        value=value.transpose(1,2).reshape(len(x),22,32)
        return self.out(value),dict(entropy=entropy,saturation=saturation,
            index_hash=hashlib.sha256(indices[:16].detach().cpu().numpy().tobytes()).hexdigest())

class Block(nn.Module):
    def __init__(self):
        super().__init__();self.norm=nn.LayerNorm(32);self.first=Stream();self.second=Stream()
        self.fuse=nn.Linear(44,22);self.ff_norm=nn.LayerNorm(32)
        self.ff=nn.Sequential(nn.Linear(32,64),nn.GELU(),nn.Linear(64,32))
    def forward(self,x,prompt,product):
        normalized=self.norm(x);a,da=self.first(normalized,prompt,False);b,db=self.second(normalized,prompt,product)
        h=x+self.fuse(torch.cat([a,b],dim=1).transpose(1,2)).transpose(1,2)
        h=h+self.ff(self.ff_norm(h))
        return h,dict(entropy=.5*(da['entropy']+db['entropy']),saturation=db['saturation'],
            routing_hash=hashlib.sha256((da['index_hash']+db['index_hash']).encode()).hexdigest())

class Net(nn.Module):
    def __init__(self,categories,outputs):
        super().__init__();self.numeric_weight=nn.Parameter(torch.randn(21,32)*.1);self.numeric_bias=nn.Parameter(torch.randn(21,32)*.02)
        self.category=nn.Linear(categories+1,32);self.decoder=nn.Linear(32,1);self.blocks=nn.ModuleList([Block() for _ in range(2)])
        self.head=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,64),nn.GELU(),nn.Linear(64,outputs))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
    def forward(self,z,cat,mechanism):
        h=z[:,:,None]*self.numeric_weight[None]+self.numeric_bias[None]
        initial=h;target=z[:,:,None];before=.5*(self.decoder(h)-target).square().sum(-1)
        auxiliary=(self.decoder(h)-target).square().mean()
        if mechanism.endswith('_pc'):
            with torch.enable_grad():
                if not h.requires_grad:h=h.detach().requires_grad_(True)
                eta=.2/(1+self.decoder.weight.detach().square().sum())
                for _ in range(2):h=h-eta*torch.autograd.grad(.5*(self.decoder(h)-target).square().sum(),h,create_graph=self.training)[0]
        after=.5*(self.decoder(h)-target).square().sum(-1)
        diag=dict(energy_before=float(before.detach().mean()),energy_after=float(after.detach().mean()),
            PC_movement=float((h-initial).detach().square().mean().sqrt()))
        h=torch.cat([h,self.category(cat)[:,None]],dim=1);ds=[]
        for block in self.blocks:h,d=block(h,mechanism.startswith('prompt'),('product' in mechanism));ds.append(d)
        diag.update(attention_entropy=float(np.mean([d['entropy'] for d in ds])),
            exp_saturation_fraction=float(np.mean([d['saturation'] for d in ds])),
            routing_sha256=hashlib.sha256(''.join(d['routing_hash'] for d in ds).encode()).hexdigest())
        return self.head(h.mean(1)),auxiliary,diag

def recommended_configs():
    return [dict(id=f'M_{origin}_{mechanism}',method='arithmetic_attention',line='arithmetic_attention',origin=origin,
        mechanism=mechanism,max_steps=120,checkpoints=[0,20,40,80,120],lr=.001,weight_decay=.0001,auxiliary_weight=.01)
        for origin in ('time','direct') for mechanism in ('data_additive','data_product','prompt_additive','prompt_product','prompt_product_pc')]

class Model:
    def __init__(self,config):self.config=dict(config)
    def bind_ids(self,fit_ids,query_ids):
        f,q=np.asarray(fit_ids).copy(),np.asarray(query_ids).copy()
        if len(set(f.tolist()))!=len(f) or len(set(q.tolist()))!=len(q) or set(f.tolist())&set(q.tolist()):raise ValueError('Actual FIT/query roles')
        self.fit_ids,self.query_ids=f,q
    def decode(self,x,value):
        if self.config['origin']=='time':
            p=np.asarray(x,float)[:,22:24].copy()
            if not np.isfinite(p).all() or (p<=0).any():raise ValueError('Legal parent')
            p[:,1]=np.maximum(p[:,1]+value[:,0]*self.unit[1],1e-6);return p
        return np.maximum(self.baseline+value*self.unit,1e-6)
    def predict(self,x):
        self.net.eval()
        with torch.no_grad():value=self.net(*self.pre.transform(x),self.config['mechanism'])[0].detach().numpy()
        return self.decode(x,value)
    def fit(self,x,y,selection=None,fixed=None,seed=20261002):
        x,y=np.asarray(x,float),np.asarray(y,float)
        if not hasattr(self,'fit_ids') or len(self.fit_ids)!=len(x):raise ValueError('IDs required')
        if x.shape!=(len(y),24) or y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any():raise ValueError('FIT')
        torch.manual_seed(seed);c=self.config;self.pre=Preprocessor().fit(x);z,cat=self.pre.transform(x)
        self.unit=y.mean(0);self.baseline=np.median(y,axis=0)
        target=(y[:,1:2]-x[:,23:24])/self.unit[1] if c['origin']=='time' else (y-self.baseline)/self.unit
        if not np.isfinite(target).all():raise ValueError('Own-FIT OOF parent')
        ty=torch.tensor(target,dtype=DTYPE);self.net=Net(len(self.pre.categories),target.shape[1])
        initial={n:v.detach().clone() for n,v in self.net.state_dict().items()};self.initial_parameter_sha256=state_hash(initial)
        budget=c['max_steps'] if fixed is None else int(fixed)
        if not 0<=budget<=c['max_steps']:raise ValueError('Frozen step')
        checkpoints=set(c['checkpoints']) if fixed is None else {0,budget}
        curves=[];events=[];best=-float('inf');chosen=0;selected=initial
        def record(step):
            nonlocal best,chosen,selected
            self.net.eval()
            with torch.no_grad():v,aux,diag=self.net(z,cat,c['mechanism']);p=self.decode(x,v.detach().numpy())
            row=dict(step=step,training=metric(y,p),auxiliary=float(aux.detach()),**diag,
                actual_parameter_sha256=state_hash(self.net.state_dict()),initial_parameter_sha256=self.initial_parameter_sha256,
                preprocessing_sha256=self.pre.digest(),floor_fraction=float(np.mean(p<=1e-6)),FIT_only=True,
                numeric_RMS_movement=float((self.net.numeric_weight.detach()-initial['numeric_weight']).square().mean().sqrt()),
                prompt_RMS_movement=float((self.net.blocks[0].second.prompt.detach()-initial['blocks.0.second.prompt']).square().mean().sqrt()))
            if fixed is None and selection is not None:
                row['selection']=metric(selection[1],self.predict(selection[0]));score=row['selection']['score']
            else:score=step
            curves.append(row)
            if score>best:best=score;chosen=step;selected={n:v.detach().clone() for n,v in self.net.state_dict().items()}
        record(0);opt=torch.optim.AdamW(self.net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
        for step in range(1,budget+1):
            self.net.train();opt.zero_grad(set_to_none=True);value,aux,diag=self.net(z,cat,c['mechanism'])
            mae=(value-ty).abs().mean();loss=mae+c['auxiliary_weight']*aux
            if not torch.isfinite(loss):raise ValueError('Objective')
            loss.backward()
            def grad(prefix):
                parts=[p.grad.flatten() for n,p in self.net.named_parameters() if n.startswith(prefix) and p.grad is not None]
                return float(torch.cat(parts).norm()) if parts else 0.
            events.append(dict(step=step,FIT_only=True,rows=len(x),FIT_MAE=float(mae.detach()),auxiliary=float(aux.detach()),
                numeric_gradient_norm=grad('numeric_weight'),second_stream_gradient_norm=grad('blocks.0.second'),
                prompt_gradient_norm=grad('blocks.0.second.prompt'),**diag))
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.net.parameters()):raise ValueError('Gradient')
            nn.utils.clip_grad_norm_(self.net.parameters(),2.);opt.step()
            if step in checkpoints or step==budget:record(step)
        self.net.load_state_dict(selected);self.net.eval();self.steps=chosen
        return dict(steps=chosen,parameters=sum(p.numel() for p in self.net.parameters()),curves=curves,stage_events=events)

def create(config):return Model(config)
