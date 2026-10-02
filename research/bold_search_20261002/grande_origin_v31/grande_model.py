"""Independent small GRANDE-inspired hard routing; official FIT-only regression."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import copy,hashlib
import numpy as np
import torch
from torch import nn
from common import metric
torch.set_num_threads(1)
DTYPE=torch.float64

def state_hash(state):
    h=hashlib.sha256()
    for name,value in sorted(state.items()):h.update(name.encode());h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()

class HardmaxSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx,probability):
        return torch.nn.functional.one_hot(probability.argmax(-1),probability.shape[-1]).to(probability.dtype)
    @staticmethod
    def backward(ctx,gradient):return gradient

class RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx,probability):return torch.round(probability)
    @staticmethod
    def backward(ctx,gradient):return gradient

def hard_probability(z):return RoundSTE.apply(.5*(z/(1+z.abs())+1))

class Preprocessor:
    def fit(self,x):
        a=np.asarray(x,float)
        if a.ndim!=2 or a.shape[1]!=24 or not np.isfinite(a[:,:22]).all():raise ValueError('Official raw22')
        self.center=a[:,:21].mean(0);self.scale=np.maximum(a[:,:21].std(0),1e-8)
        self.categories=np.unique(a[:,21]);return self
    def transform(self,x):
        a=np.asarray(x,float)
        if a.ndim!=2 or a.shape[1]!=24 or not np.isfinite(a[:,:22]).all():raise ValueError('Official raw22')
        codes=np.full(len(a),len(self.categories),int)
        for i,c in enumerate(self.categories):codes[a[:,21]==c]=i
        one=np.eye(len(self.categories)+1)[codes]
        return torch.tensor(np.concatenate([(a[:,:21]-self.center)/self.scale,one],1),dtype=DTYPE)
    def digest(self):return hashlib.sha256(self.center.tobytes()+self.scale.tobytes()+self.categories.tobytes()).hexdigest()

class Net(nn.Module):
    def __init__(self,fit_z,outputs,trees=32,depth=3):
        super().__init__();d=fit_z.shape[1];nodes=2**depth-1;leaves=2**depth
        self.trees,self.depth=trees,depth
        logits=torch.randn(trees,nodes,d,dtype=DTYPE)*.01
        feature=torch.randint(d,(trees,nodes))
        logits.scatter_(-1,feature[...,None],.2)
        self.feature_logits=nn.Parameter(logits)
        quantiles=torch.rand(trees,nodes,d,dtype=DTYPE)*.8+.1
        # Per-field candidate thresholds depend only on FIT features.
        thresholds=torch.stack([torch.quantile(fit_z[:,j],quantiles[:,:,j].reshape(-1)).reshape(trees,nodes) for j in range(d)],-1)
        self.thresholds=nn.Parameter(thresholds)
        self.responses=nn.Parameter(torch.randn(trees,leaves,outputs,dtype=DTYPE)*.002)
        self.global_logits=nn.Parameter(torch.zeros(trees,dtype=DTYPE))
        self.leaf_logits=nn.Parameter(torch.zeros(trees,leaves,dtype=DTYPE))
        indices=[];right=[]
        for leaf in range(leaves):
            node=0;row=[];bits=[]
            for level in range(depth):
                bit=(leaf>>(depth-level-1))&1;row.append(node);bits.append(bit);node=2*node+1+bit
            indices.append(row);right.append(bits)
        self.register_buffer('path_nodes',torch.tensor(indices,dtype=torch.long))
        self.register_buffer('path_right',torch.tensor(right,dtype=DTYPE))
    def paths(self,z,learn_routing):
        selector=HardmaxSTE.apply(self.feature_logits.softmax(-1))
        if not learn_routing:selector=selector.detach()
        threshold=(self.thresholds*selector).sum(-1)
        if not learn_routing:threshold=threshold.detach()
        selected=torch.einsum('bd,end->ben',z,selector)
        left=hard_probability(threshold[None]-selected)
        if not learn_routing:left=left.detach()
        on_path=left[:,:,self.path_nodes]
        paths=(on_path*(1-self.path_right)+self.path_right*(1-on_path)).prod(-1)
        return paths
    def forward(self,z,mechanism,details=False):
        paths=self.paths(z,mechanism!='fixed_uniform')
        per_tree=torch.einsum('bel,elo->beo',paths,self.responses)
        if mechanism=='learned_leaf':weight_logits=torch.einsum('bel,el->be',paths,self.leaf_logits)
        elif mechanism=='learned_global':weight_logits=self.global_logits[None].expand(len(z),-1)
        else:weight_logits=torch.zeros(len(z),self.trees,dtype=DTYPE)
        weights=weight_logits.softmax(-1);value=(weights[:,:,None]*per_tree).sum(1)
        if details:return value,paths,weights
        return value

def recommended_configs():
    return [dict(id=f'G_{origin}_{mechanism}',method='gradient_hard_tree',origin=origin,mechanism=mechanism,
        max_steps=120,checkpoints=[0,20,40,80,120],lr=.01,trees=32,depth=3,line='gradient_hard_tree')
        for origin in ('time','direct') for mechanism in ('fixed_uniform','learned_uniform','learned_global','learned_leaf')]

class Model:
    def __init__(self,config):self.config=dict(config)
    def bind_ids(self,fit_ids,query_ids):
        f,q=np.asarray(fit_ids).copy(),np.asarray(query_ids).copy()
        if len(set(f.tolist()))!=len(f) or len(set(q.tolist()))!=len(q) or set(f.tolist())&set(q.tolist()):raise ValueError('FIT/query identities')
        self.fit_ids,self.query_ids=f,q
    def values(self,z):
        value=self.net(z,self.config['mechanism'])
        if self.config['origin']=='time':
            with torch.no_grad():reference=self.reference(z,'fixed_uniform')
            value=value-reference
        return value
    def decode(self,x,value):
        if self.config['origin']=='time':
            p=np.asarray(x,float)[:,22:24].copy()
            if not np.isfinite(p).all() or (p<=0).any():raise ValueError('Legal parent')
            p[:,1]=np.maximum(p[:,1]+value[:,0]*self.unit[1],1e-6);return p
        return np.maximum(self.baseline+value*self.unit,1e-6)
    def predict(self,x):
        self.net.eval()
        with torch.no_grad():value=self.values(self.pre.transform(x)).numpy()
        return self.decode(x,value)
    def fit(self,x,y,selection=None,fixed=None,seed=20261002):
        x,y=np.asarray(x,float),np.asarray(y,float)
        if not hasattr(self,'fit_ids') or len(self.fit_ids)!=len(x):raise ValueError('Actual IDs required')
        if x.shape!=(len(y),24) or y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any():raise ValueError('FIT')
        c=self.config;torch.manual_seed(seed);self.pre=Preprocessor().fit(x);z=self.pre.transform(x)
        self.unit=y.mean(0);self.baseline=np.median(y,axis=0)
        target=(y[:,1:2]-x[:,23:24])/self.unit[1] if c['origin']=='time' else (y-self.baseline)/self.unit
        if not np.isfinite(target).all():raise ValueError('Own-FIT lawful OOF offset')
        ty=torch.tensor(target,dtype=DTYPE);self.net=Net(z,target.shape[1],c['trees'],c['depth'])
        self.reference=copy.deepcopy(self.net).eval()
        for p in self.reference.parameters():p.requires_grad_(False)
        initial={n:v.detach().clone() for n,v in self.net.state_dict().items()}
        self.initial_parameter_sha256=state_hash(initial);reference_hash=state_hash(self.reference.state_dict())
        budget=c['max_steps'] if fixed is None else int(fixed)
        if not 0<=budget<=c['max_steps']:raise ValueError('Frozen step')
        checkpoints=set(c['checkpoints']) if fixed is None else {0,budget}
        events=[];curves=[];best=-float('inf');chosen=0;selected=initial
        first_features=initial['feature_logits'].argmax(-1)
        def record(step):
            nonlocal best,chosen,selected
            with torch.no_grad():
                value=self.values(z);p=self.decode(x,value.numpy());_,paths,weights=self.net(z,c['mechanism'],True)
            row=dict(step=step,training=metric(y,p),actual_parameter_sha256=state_hash(self.net.state_dict()),
                initial_parameter_sha256=self.initial_parameter_sha256,preprocessing_sha256=self.pre.digest(),
                reference_unchanged=state_hash(self.reference.state_dict())==reference_hash,
                route_feature_turnover=float((first_features!=self.net.feature_logits.argmax(-1)).double().mean()),
                threshold_RMS_movement=float((self.net.thresholds.detach()-initial['thresholds']).square().mean().sqrt()),
                response_RMS_movement=float((self.net.responses.detach()-initial['responses']).square().mean().sqrt()),
                global_weight_RMS_movement=float((self.net.global_logits.detach()-initial['global_logits']).square().mean().sqrt()),
                leaf_weight_RMS_movement=float((self.net.leaf_logits.detach()-initial['leaf_logits']).square().mean().sqrt()),
                estimator_weight_entropy=float(-(weights*weights.clamp_min(1e-30).log()).sum(-1).mean()),
                hard_path_mass_exact=bool(torch.equal(paths.sum(-1),torch.ones(len(z),c['trees'],dtype=DTYPE))),
                floor_fraction=float(np.mean(p<=1e-6)),FIT_only=True)
            if fixed is None and selection is not None:
                row['selection']=metric(selection[1],self.predict(selection[0]));score=row['selection']['score']
            else:score=step
            curves.append(row)
            if score>best:best=score;chosen=step;selected={n:v.detach().clone() for n,v in self.net.state_dict().items()}
        record(0);optimizer=torch.optim.Adam(self.net.parameters(),lr=c['lr'])
        for step in range(1,budget+1):
            optimizer.zero_grad(set_to_none=True);value=self.values(z);loss=(value-ty).abs().mean()
            if not torch.isfinite(loss):raise ValueError('FIT objective')
            loss.backward()
            def norm(name):
                p=getattr(self.net,name);return float(p.grad.norm()) if p.grad is not None else 0.
            events.append(dict(step=step,FIT_only=True,rows=len(x),FIT_MAE=float(loss.detach()),
                feature_gradient_norm=norm('feature_logits'),threshold_gradient_norm=norm('thresholds'),
                response_gradient_norm=norm('responses'),global_weight_gradient_norm=norm('global_logits'),
                leaf_weight_gradient_norm=norm('leaf_logits'),reference_unchanged=state_hash(self.reference.state_dict())==reference_hash))
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.net.parameters()):raise ValueError('Gradient')
            nn.utils.clip_grad_norm_(self.net.parameters(),2.);optimizer.step()
            if step in checkpoints or step==budget:record(step)
        self.net.load_state_dict(selected);self.net.eval();self.steps=chosen
        if state_hash(self.reference.state_dict())!=reference_hash:raise ValueError('Frozen reference moved')
        return dict(steps=chosen,parameters=sum(p.numel() for p in self.net.parameters()),curves=curves,stage_events=events)

def create(config):return Model(config)
