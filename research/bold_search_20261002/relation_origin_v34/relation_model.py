"""Independent shared feature topology and adaptive bilinear edge interactions, trained on official FIT."""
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


def allowed_edges(n=23):
    a=~torch.eye(n,dtype=torch.bool)
    a[:,0]=False
    return a

def topology_from_score(score,bias,learned=True):
    allowed=allowed_edges(score.shape[-1]).to(score.device)[None]
    probs=(score+bias).sigmoid()*allowed
    hard=((probs>.5)&allowed).to(score.dtype)
    empty=hard.sum(-1)==0
    pick=score.masked_fill(~allowed,-torch.inf).argmax(-1)
    fallback=torch.zeros_like(hard).scatter_(-1,pick[...,None],empty[...,None].to(score.dtype))
    hard=hard+fallback
    # Hard forward; explicitly declared sigmoid surrogate derivative.
    adj=hard+(probs-probs.detach()) if learned else hard.detach()
    return adj,empty

def graph_weights(scores,adj):
    allowed=allowed_edges(scores.shape[-1]).to(scores.device)[None,None]
    # Author-style finite mask for learned topology, strict structural pruning.
    logits=(scores+(1-adj[None])*(-10000)).masked_fill(~allowed,-torch.inf)
    return logits.softmax(-1)

class GraphAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight=nn.Linear(32,32);self.value=nn.Linear(32,32);self.out=nn.Linear(32,32)
        self.relation=nn.Parameter(torch.ones(4,8))
        self.col_head=nn.Parameter(torch.randn(4,23,10)*.1)
        self.col_tail=nn.Parameter(torch.randn(4,23,10)*.1)
        self.topology_bias=nn.Parameter(torch.zeros(()))
        with torch.no_grad():
            a,e=topology_from_score(self.column_score(),self.topology_bias,False)
        self.register_buffer('initial_adjacency',a)
        self.register_buffer('initial_empty',e)
    def column_score(self):
        h=torch.nn.functional.normalize(self.col_head,dim=-1)
        t=torch.nn.functional.normalize(self.col_tail,dim=-1)
        return h@t.transpose(-1,-2)
    def adjacency(self,mechanism):
        if mechanism.startswith('unmasked'):
            return allowed_edges()[None].expand(4,-1,-1).to(self.col_head.dtype),torch.zeros(4,23,dtype=torch.bool)
        if mechanism=='frozen_graph':
            return self.initial_adjacency,self.initial_empty
        return topology_from_score(self.column_score(),self.topology_bias,True)
    def forward(self,x,mechanism):
        def heads(t):return t.reshape(len(x),23,4,8).transpose(1,2)
        q=heads(self.weight(x));v=heads(self.value(x))
        relation=torch.ones_like(self.relation) if mechanism=='learned_fixed_relation' else self.relation
        scores=(q*relation[None,:,None])@q.transpose(-1,-2)/np.sqrt(8)
        adj,empty=self.adjacency(mechanism);weights=graph_weights(scores,adj)
        value=(weights@v).transpose(1,2).reshape(len(x),23,32)
        illegal=torch.where(adj[None].detach()<.5,weights.detach(),0.)
        d=dict(graph_density=float(adj.detach().mean()),backoff_fraction=float(empty.float().mean()),
            graph_edge_changes=int((adj.detach()!=self.initial_adjacency).sum()),
            topology_sha256=hashlib.sha256(adj.detach().cpu().numpy().tobytes()).hexdigest(),
            attention_entropy=float(-(weights.detach()*weights.detach().clamp_min(1e-12).log()).sum(-1).mean()),
            closed_edge_mass_max=float(illegal.max()),max_abs_edge_score=float(scores.detach().abs().max()))
        return self.out(value),d

class Block(nn.Module):
    def __init__(self):
        super().__init__();self.norm=nn.LayerNorm(32);self.attention=GraphAttention()
        self.ff_norm=nn.LayerNorm(32);self.ff=nn.Sequential(nn.Linear(32,64),nn.GELU(),nn.Linear(64,32))
    def forward(self,x,mechanism):
        a,d=self.attention(self.norm(x),mechanism)
        h=x+a
        return h+self.ff(self.ff_norm(h)),d

class Net(nn.Module):
    def __init__(self,categories,outputs):
        super().__init__()
        self.numeric_weight=nn.Parameter(torch.randn(21,32)*.1)
        self.numeric_bias=nn.Parameter(torch.randn(21,32)*.02)
        self.category=nn.Linear(categories+1,32);self.decoder=nn.Linear(32,1)
        self.cls=nn.Parameter(torch.randn(1,1,32)*.1)
        self.blocks=nn.ModuleList([Block() for _ in range(2)])
        self.head=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,64),nn.GELU(),nn.Linear(64,outputs))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
    def configure(self,mechanism):
        for block in self.blocks:
            learn=mechanism.startswith('learned')
            for p in (block.attention.col_head,block.attention.col_tail,block.attention.topology_bias):p.requires_grad_(learn)
            block.attention.relation.requires_grad_(mechanism!='learned_fixed_relation')
    def forward(self,z,cat,mechanism):
        h=z[:,:,None]*self.numeric_weight[None]+self.numeric_bias[None]
        initial=h;target=z[:,:,None]
        before=.5*(self.decoder(h)-target).square().sum(-1)
        aux=(self.decoder(h)-target).square().mean()
        if mechanism.endswith('_pc'):
            with torch.enable_grad():
                if not h.requires_grad:h=h.detach().requires_grad_(True)
                eta=.2/(1+self.decoder.weight.detach().square().sum())
                for _ in range(2):
                    h=h-eta*torch.autograd.grad(.5*(self.decoder(h)-target).square().sum(),h,create_graph=self.training)[0]
        after=.5*(self.decoder(h)-target).square().sum(-1)
        movement=float((h-initial).detach().square().mean().sqrt())
        h=torch.cat([self.cls.expand(len(h),-1,-1),h,self.category(cat)[:,None]],1)
        ds=[]
        for b in self.blocks:h,d=b(h,mechanism);ds.append(d)
        readout=h[:,1:].mean(1) if mechanism=='unmasked_mean' else h[:,0]
        diag=dict(energy_before=float(before.detach().mean()),energy_after=float(after.detach().mean()),
            PC_movement=movement)
        diag.update(attention_entropy=float(np.mean([d['attention_entropy'] for d in ds])),
            graph_density=float(np.mean([d['graph_density'] for d in ds])),
            backoff_fraction=float(np.mean([d['backoff_fraction'] for d in ds])),
            graph_edge_changes=sum(d['graph_edge_changes'] for d in ds),
            closed_edge_mass_max=max(d['closed_edge_mass_max'] for d in ds),
            max_abs_edge_score=max(d['max_abs_edge_score'] for d in ds),
            topology_sha256=hashlib.sha256(''.join(d['topology_sha256'] for d in ds).encode()).hexdigest())
        return self.head(readout),aux,diag

def recommended_configs():
    modes=('unmasked_mean','unmasked_readout','frozen_graph','learned_fixed_relation','learned_graph','learned_graph_pc')
    return [dict(id=f'F_{origin}_{m}',method='relation_graph',line='relation_graph',origin=origin,
        mechanism=m,max_steps=120,checkpoints=[0,20,40,80,120],lr=.001,weight_decay=.0001,auxiliary_weight=.01)
        for origin in ('time','direct') for m in modes]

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
        ty=torch.tensor(target,dtype=DTYPE);self.net=Net(len(self.pre.categories),target.shape[1]);self.net.configure(c['mechanism'])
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
                topology_RMS_movement=float((self.net.blocks[0].attention.col_head.detach()-initial['blocks.0.attention.col_head']).square().mean().sqrt()),
                relation_RMS_movement=float((self.net.blocks[0].attention.relation.detach()-initial['blocks.0.attention.relation']).square().mean().sqrt()))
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
                numeric_gradient_norm=grad('numeric_weight'),topology_gradient_norm=grad(('blocks.0.attention.col_head','blocks.0.attention.col_tail','blocks.0.attention.topology_bias')),
                relation_gradient_norm=grad('blocks.0.attention.relation'),readout_gradient_norm=grad('cls'),**diag))
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.net.parameters()):raise ValueError('Gradient')
            nn.utils.clip_grad_norm_(self.net.parameters(),2.);opt.step()
            if step in checkpoints or step==budget:record(step)
        self.net.load_state_dict(selected);self.net.eval();self.steps=chosen
        return dict(steps=chosen,parameters=sum(p.numel() for p in self.net.parameters()),curves=curves,stage_events=events)

def create(config):return Model(config)
