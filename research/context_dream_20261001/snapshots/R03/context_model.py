"""Scratch-trained tabular context learning; no external checkpoint or service.

Reference labels are official FIT-row labels only. Query labels are never an
argument to Model.predict. Row identifiers serve exclusion checks, not features.
"""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
import copy, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)

def wmape(y,p):
    return float(np.abs(np.asarray(y)-np.asarray(p)).sum()/np.abs(y).sum())

def assert_disjoint(reference_ids,query_ids):
    if set(np.asarray(reference_ids).tolist()) & set(np.asarray(query_ids).tolist()):
        raise ValueError('Reference/query labels overlap')

class Net(nn.Module):
    def __init__(self,d,cfg):
        super().__init__(); self.cfg=cfg; w=cfg.get('width',48)
        if cfg['family'].startswith('spline'):
            self.register_buffer('knots',torch.linspace(-2,2,5)[None,:].repeat(d,1))
            self.ridge=nn.Parameter(torch.zeros(1+d+d*5))
            self.metric=nn.Parameter(torch.zeros(d))
            return
        if cfg['family'].startswith('bayes'):
            self.basis=nn.Sequential(nn.Linear(d,16),nn.Tanh())
            if cfg.get('fixed_basis',False):
                for p in self.basis.parameters():p.requires_grad_(False)
            self.ridge=nn.Parameter(torch.zeros(1+d+16))
            self.metric=nn.Parameter(torch.zeros(d))
            return
        self.base=nn.Sequential(nn.Linear(d,w),nn.GELU(),nn.Linear(w,w),nn.GELU(),nn.Linear(w,1))
        nn.init.zeros_(self.base[-1].weight);nn.init.zeros_(self.base[-1].bias)
        if cfg['family']=='mlp':return
        self.row=nn.Sequential(nn.Linear(d+1,w),nn.GELU(),nn.LayerNorm(w))
        self.query=nn.Sequential(nn.Linear(d,w),nn.GELU(),nn.LayerNorm(w))
        self.key=nn.Linear(w,w,bias=False)
        self.gate=nn.Linear(w,1);nn.init.zeros_(self.gate.weight);nn.init.constant_(self.gate.bias,-2.)
        self.metric=nn.Parameter(torch.zeros(d))
        if cfg.get('context_self_attention',True):
            self.block=nn.TransformerEncoderLayer(w,4,2*w,dropout=0.,activation='gelu',batch_first=True,norm_first=True)
        else:self.block=nn.Identity()
    def forward(self,q,cx=None,cy=None):
        if self.cfg['family'].startswith(('bayes','spline')):
            def features(x):
                nonlinear=torch.relu(x[...,None]-self.knots).flatten(-2) if self.cfg['family'].startswith('spline') else self.basis(x)
                return torch.cat([torch.ones_like(x[...,:1]),x,nonlinear],-1)
            px=features(cx);pq=features(q)
            if self.cfg['family']=='bayes_retrieval':
                distance=((cx-q[:,None,:]).square()*torch.exp(self.metric.clamp(-3,3))).mean(-1)
                weights=torch.softmax(-distance,-1)*cx.shape[1]
            else:weights=torch.ones_like(cy)
            normal=px.transpose(1,2)@(px*weights[...,None])
            penalty=torch.nn.functional.softplus(self.ridge)+.001
            normal=normal+torch.diag(penalty)[None,:,:]
            rhs=px.transpose(1,2)@(cy*weights)[...,None]
            coefficients=torch.linalg.solve(normal,rhs).squeeze(-1)
            return (pq*coefficients).sum(-1)
        base=self.base(q).squeeze(-1)
        if self.cfg['family']=='mlp':return base
        rows=self.block(self.row(torch.cat([cx,cy[...,None]],-1)))
        query=self.query(q)
        score=(self.key(rows)*query[:,None,:]).sum(-1)/np.sqrt(query.shape[-1])
        distance=((cx-q[:,None,:]).square()*torch.exp(self.metric.clamp(-3,3))).mean(-1)
        score=score-distance
        weights=torch.softmax(score,-1)
        residual=cy-self.base(cx).squeeze(-1)
        correction=(weights*residual).sum(-1)
        return base+torch.sigmoid(self.gate(query)).squeeze(-1)*correction

class Model:
    def __init__(self,cfg,x,y,ids,seed):
        torch.manual_seed(seed);self.cfg=dict(cfg);self.seed=int(seed)
        self.center=np.asarray(x,float).mean(0);self.scale=np.asarray(x,float).std(0)
        self.scale=np.maximum(self.scale,1e-6)
        target=np.log(y) if cfg.get('log_target',False) else np.asarray(y)
        self.y_center=float(np.median(target));self.y_scale=max(float(np.std(target)),.01 if cfg.get('log_target',False) else 1.)
        self.bank_x=torch.tensor(self.normalize(x),dtype=torch.float32)
        self.bank_y=torch.tensor((target-self.y_center)/self.y_scale,dtype=torch.float32)
        self.ids=np.asarray(ids).copy();self.net=Net(x.shape[1],self.cfg)
        if cfg['family'].startswith('spline'):
            self.net.knots.copy_(torch.quantile(self.bank_x,torch.tensor([.1,.3,.5,.7,.9]),dim=0).T)
        self.eval_permutations=[np.random.default_rng(seed+900+i).permutation(len(x)) for i in range(3)]
    def normalize(self,x):return np.clip((np.asarray(x,float)-self.center)/self.scale,-6,6)
    def references(self,q,excluded=None,training=False,generator=None):
        b,n=len(q),len(self.bank_x);k=min(self.cfg.get('context_size',32),n-1)
        if self.cfg['family'] in ('retrieval','bayes_retrieval'):
            distance=torch.cdist(q,self.bank_x).square()
            if excluded is not None:distance[torch.arange(b),excluded]=float('inf')
            pool=distance.topk(min(k*3,n-1) if training else k,largest=False).indices
            if training:
                ranks=torch.rand(pool.shape,generator=generator).argsort(1)[:,:k]
                return pool.gather(1,ranks)
            return pool
        if training:
            r=torch.rand((b,n),generator=generator)
            if excluded is not None:r[torch.arange(b),excluded]=-1.
            return r.topk(k,dim=1).indices
        indices=[]
        for i in range(b):
            perm=self.eval_permutations[0]
            if excluded is not None:perm=perm[perm!=int(excluded[i])]
            indices.append(perm[:k])
        return torch.tensor(np.array(indices),dtype=torch.long)
    def predict(self,x,query_ids=None,allow_training_rows=False,reference_label_override=None):
        if query_ids is not None and not allow_training_rows:assert_disjoint(self.ids,query_ids)
        excluded=None
        if allow_training_rows:
            if query_ids is None:raise ValueError('Training diagnostics need exclusion IDs')
            lookup={v:i for i,v in enumerate(self.ids.tolist())}
            excluded=torch.tensor([lookup[v] for v in np.asarray(query_ids).tolist()],dtype=torch.long)
        q=torch.tensor(self.normalize(x),dtype=torch.float32);outputs=[];self.net.eval()
        labels=self.bank_y if reference_label_override is None else torch.tensor(reference_label_override,dtype=torch.float32)
        if len(labels)!=len(self.bank_y):raise ValueError('Reference label override size')
        with torch.no_grad():
            for start in range(0,len(q),64):
                qb=q[start:start+64];ex=None if excluded is None else excluded[start:start+64]
                if self.cfg['family']=='mlp':p=self.net(qb)
                else:
                    ix=self.references(qb,ex)
                    if ex is None and self.cfg['family'] in ('bayes_global','spline_global'):
                        ix=ix[:1]  # Same reference bank: solve once for this query batch.
                    p=self.net(qb,self.bank_x[ix],labels[ix])
                outputs.append(p.numpy())
        output=np.concatenate(outputs).astype(float)*self.y_scale+self.y_center
        if self.cfg.get('log_target',False):output=np.exp(np.clip(output,-20,20))
        return np.maximum(output,1e-6)
    def save(self,path):
        torch.save({'config':self.cfg,'seed':self.seed,'center':torch.tensor(self.center),'scale':torch.tensor(self.scale),
            'y_center':self.y_center,'y_scale':self.y_scale,'bank_x':self.bank_x,'bank_y':self.bank_y,
            'ids':self.ids.tolist(),'state_dict':self.net.state_dict()},path)
    @classmethod
    def load(cls,path):
        z=torch.load(path,map_location='cpu',weights_only=True);obj=cls.__new__(cls)
        obj.cfg=z['config'];obj.seed=z['seed'];obj.center=z['center'].numpy();obj.scale=z['scale'].numpy()
        obj.y_center=z['y_center'];obj.y_scale=z['y_scale'];obj.bank_x=z['bank_x'];obj.bank_y=z['bank_y'];obj.ids=np.array(z['ids'])
        obj.net=Net(len(obj.center),obj.cfg);obj.net.load_state_dict(z['state_dict'])
        obj.eval_permutations=[np.random.default_rng(obj.seed+900+i).permutation(len(obj.bank_x)) for i in range(3)]
        return obj

def fit(cfg,x,y,ids,seed,selection=None,fixed_steps=None,callback=None):
    model=Model(cfg,x,y,ids,seed);rng=torch.Generator().manual_seed(seed+101)
    optimizer=torch.optim.AdamW(model.net.parameters(),lr=cfg.get('learning_rate',.001),weight_decay=.001)
    limit=int(cfg.get('max_steps',1200) if fixed_steps is None else fixed_steps)
    best_metric=float('inf');best_steps=0;curves=[];last_improvement=0;started=time.monotonic()
    best=copy.deepcopy(model.net.state_dict())
    def check(step):
        nonlocal best_metric,best_steps,best,last_improvement
        tp=model.predict(x,ids,True)
        row={'step':step,'train_leave_self_out_wmape':wmape(y,tp),'seconds':time.monotonic()-started}
        if selection is not None:
            sx,sy,sids=selection;sp=model.predict(sx,sids)
            score=wmape(sy,sp);row['selection_wmape']=score
            if score<best_metric-1e-6:
                best_metric=score;best_steps=step;last_improvement=step;best=copy.deepcopy(model.net.state_dict())
        curves.append(row)
    if selection is not None:check(0)
    for step in range(1,limit+1):
        if callback:callback()
        model.net.train();qi=torch.randint(len(x),(cfg.get('batch_size',64),),generator=rng)
        q=model.bank_x[qi];target=model.bank_y[qi]
        if cfg['family']=='mlp':pred=model.net(q)
        else:
            ix=model.references(q,qi,True,rng)
            if torch.any(ix==qi[:,None]):raise AssertionError('Query label in its own context')
            pred=model.net(q,model.bank_x[ix],model.bank_y[ix])
        loss=torch.abs(pred-target).mean()
        optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.net.parameters(),2.);optimizer.step()
        if step%100==0 or step==limit:
            check(step)
            if selection is not None and step-last_improvement>=400:break
    if selection is not None:model.net.load_state_dict(best)
    else:best_steps=limit
    return model,{'steps':best_steps,'curves':curves,'training_seconds':time.monotonic()-started,
                  'external_pretrained_weights':False,'context_source':'current fit rows only','query_label_as_input':False}
