"""Scratch-trained alternating feature/row context, with masked labels and thinking rows."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import copy,hashlib
import numpy as np
import torch
from torch import nn
from common import metric
torch.set_num_threads(1)
DTYPE=torch.float32

def state_hash(state):
    h=hashlib.sha256()
    for name,value in sorted(state.items()):h.update(name.encode());h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()

class Preprocessor:
    def fit(self,x):
        a=np.asarray(x,float)
        if a.ndim!=2 or a.shape[1]!=24 or not np.isfinite(a[:,:22]).all():raise ValueError('Official raw22')
        self.center=a[:,:21].mean(0);self.scale=np.maximum(a[:,:21].std(0),1e-8)
        self.categories=np.unique(a[:,21]);return self
    def transform(self,x):
        a=np.asarray(x,float)
        if a.ndim!=2 or a.shape[1]!=24 or not np.isfinite(a[:,:22]).all():raise ValueError('Official raw22')
        z=torch.tensor((a[:,:21]-self.center)/self.scale,dtype=DTYPE).reshape(-1,7,3)
        codes=np.full(len(a),len(self.categories),dtype=int)
        for i,c in enumerate(self.categories):codes[a[:,21]==c]=i
        cat=torch.nn.functional.one_hot(torch.tensor(codes),len(self.categories)+1).to(DTYPE)
        return z,cat
    def digest(self):return hashlib.sha256(self.center.tobytes()+self.scale.tobytes()+self.categories.tobytes()).hexdigest()

class RowAttention(nn.Module):
    def __init__(self):
        super().__init__();self.q=nn.Linear(32,32);self.k=nn.Linear(32,32);self.v=nn.Linear(32,32);self.out=nn.Linear(32,32)
    def heads(self,z):return z.reshape(z.shape[0],z.shape[1],4,8).permute(1,2,0,3)
    def forward(self,memory,query):
        # Features are separate batch axes. No query-to-query or query-to-memory edges.
        mk,mv,mq=[self.heads(f(memory)) for f in (self.k,self.v,self.q)]
        q,k,v=[self.heads(f(query)) for f in (self.q,self.k,self.v)]
        prob=(torch.einsum('ghrd,ghsd->ghrs',mq,mk)/np.sqrt(8)).softmax(-1)
        mout=torch.einsum('ghrs,ghsd->ghrd',prob,mv)
        logits=torch.einsum('ghqd,ghsd->ghqs',q,mk)/np.sqrt(8)
        own=(q*k).sum(-1,keepdim=True)/np.sqrt(8)
        p=torch.cat([logits,own],-1).softmax(-1)
        qout=torch.einsum('ghqs,ghsd->ghqd',p[...,:-1],mv)+p[...,-1:]*v
        def flatten(z):return z.permute(2,0,1,3).reshape(z.shape[2],z.shape[0],32)
        entropy=-(p*p.clamp_min(1e-12).log()).sum(-1).mean()
        return self.out(flatten(mout)),self.out(flatten(qout)),float(entropy.detach())

class Block(nn.Module):
    def __init__(self):
        super().__init__();self.field_norm=nn.LayerNorm(32);self.fields=nn.MultiheadAttention(32,4,dropout=0.,batch_first=True)
        self.row_norm=nn.LayerNorm(32);self.rows=RowAttention();self.ff_norm=nn.LayerNorm(32)
        self.ff=nn.Sequential(nn.Linear(32,64),nn.GELU(),nn.Linear(64,32))
    def feature(self,h):
        z=self.field_norm(h);return h+self.fields(z,z,z,need_weights=False)[0]
    def forward(self,m,q,use_rows=True):
        m,q=self.feature(m),self.feature(q);entropy=0.
        if use_rows:
            dm,dq,entropy=self.rows(self.row_norm(m),self.row_norm(q));m,q=m+dm,q+dq
        return m+self.ff(self.ff_norm(m)),q+self.ff(self.ff_norm(q)),entropy

class Net(nn.Module):
    def __init__(self,categories,outputs):
        super().__init__();self.numeric=nn.Sequential(nn.Linear(3,32),nn.GELU(),nn.Linear(32,32))
        self.category=nn.Linear(categories+1,32);self.label=nn.Linear(outputs,32)
        self.field=nn.Parameter(torch.randn(9,32)*.02);self.missing=nn.Parameter(torch.randn(32)*.02)
        self.thinking=nn.Parameter(torch.randn(4,9,32)*.02);self.decoder=nn.Linear(32,3)
        self.blocks=nn.ModuleList([Block(),Block()]);self.head=nn.Linear(32,outputs)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
    def tokens(self,z,cat,label=None):
        target=self.missing.expand(len(z),1,32) if label is None else self.label(label)[:,None,:]
        return torch.cat([self.numeric(z),self.category(cat)[:,None,:],target],1)+self.field[None,:,:]
    def correct(self,h,z,pc):
        numeric=h[:,:7];before=.5*(self.decoder(numeric)-z).square().sum(-1)
        aux=(self.decoder(numeric)-z).square().mean();initial=numeric
        if pc:
            with torch.enable_grad():
                if not numeric.requires_grad:numeric=numeric.detach().requires_grad_(True)
                eta=.2/(1+self.decoder.weight.detach().square().sum())
                for _ in range(2):
                    grad=torch.autograd.grad(.5*(self.decoder(numeric)-z).square().sum(),numeric,create_graph=self.training)[0]
                    numeric=numeric-eta*grad
            h=torch.cat([numeric,h[:,7:]],1)
        after=.5*(self.decoder(numeric)-z).square().sum(-1)
        return h,aux,dict(energy_before=float(before.detach().mean()),energy_after=float(after.detach().mean()),
                         PC_movement=float((numeric-initial).detach().square().mean().sqrt()))
    def forward(self,qz,qcat,sz,scat,sy,mechanism):
        q=self.tokens(qz,qcat);m=self.tokens(sz,scat,sy.detach())
        q,qa,diag=self.correct(q,qz,mechanism.endswith('_pc'));m,ma,_=self.correct(m,sz,mechanism.endswith('_pc'))
        use_thinking=mechanism in ('alternating_thinking','alternating_thinking_pc')
        start_think=self.thinking
        if use_thinking:m=torch.cat([m,self.thinking],0)
        entropies=[]
        for block in self.blocks:m,q,e=block(m,q,mechanism!='feature_only');entropies.append(e)
        diag.update(context_entropy=float(np.mean(entropies)),thinking_rows=4 if use_thinking else 0,
            thinking_state_movement=float((m[-4:]-start_think).detach().square().mean().sqrt()) if use_thinking else 0.)
        return self.head(q[:,-1]),.5*(qa+ma),diag

def recommended_configs():
    return [dict(id=f'A_{origin}_{mechanism}',method='axial_context',origin=origin,mechanism=mechanism,
        max_steps=320,checkpoints=[0,80,160,320],lr=.001,weight_decay=.0001,auxiliary_weight=.01,
        context_size=96,query_batch=32,evaluation_panels=2,line='axial_context')
        for origin in ('time','direct') for mechanism in ('feature_only','alternating','alternating_thinking','alternating_thinking_pc')]

class Model:
    def __init__(self,config):self.config=dict(config)
    def bind_ids(self,fit_ids,query_ids):
        f,q=np.asarray(fit_ids).copy(),np.asarray(query_ids).copy()
        if len(set(f.tolist()))!=len(f) or len(set(q.tolist()))!=len(q) or set(f.tolist())&set(q.tolist()):raise ValueError('Actual roles')
        self.fit_ids,self.query_ids=f,q
    def decode(self,x,value):
        if self.config['origin']=='time':
            p=np.asarray(x,float)[:,22:24].copy()
            if not np.isfinite(p).all() or (p<=0).any():raise ValueError('Legal parent')
            p[:,1]=np.maximum(p[:,1]+value[:,0]*self.unit[1],1e-6);return p
        return np.maximum(self.baseline+value*self.unit,1e-6)
    def episode(self,q,s):
        return self.net(self.memory_z[q],self.memory_cat[q],self.memory_z[s],self.memory_cat[s],self.memory_target[s],self.config['mechanism'])
    def panel_indices(self,excluded=()):
        excluded=set(np.asarray(excluded).tolist());panels=[]
        for order in self.panel_orders:
            selected=[i for i in order if self.memory_ids[i] not in excluded][:self.config['context_size']]
            if not selected:raise ValueError('No lawful support')
            panels.append(torch.tensor(selected,dtype=torch.long))
        return panels
    def raw_query(self,x,excluded=()):
        z,cat=self.pre.transform(x);outputs=[]
        for indices in self.panel_indices(excluded):
            chunks=[]
            for start in range(0,len(x),64):
                chunks.append(self.net(z[start:start+64],cat[start:start+64],self.memory_z[indices],self.memory_cat[indices],self.memory_target[indices],self.config['mechanism'])[0])
            outputs.append(torch.cat(chunks))
        return torch.stack(outputs).mean(0)
    def fit_values(self):
        values=[]
        for start in range(0,len(self.memory_ids),64):
            stop=min(start+64,len(self.memory_ids))
            values.append(self.raw_query(self.memory_x[start:stop],self.memory_ids[start:stop]))
        return torch.cat(values)
    def predict(self,x):
        self.net.eval()
        with torch.no_grad():v=self.raw_query(x).detach().numpy()
        return self.decode(x,v)
    def fit(self,x,y,selection=None,fixed=None,seed=20261002):
        x,y=np.asarray(x,float),np.asarray(y,float)
        if not hasattr(self,'fit_ids') or len(self.fit_ids)!=len(x):raise ValueError('IDs required')
        if x.shape!=(len(y),24) or y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any() or len(x)<6:raise ValueError('FIT')
        torch.manual_seed(seed);c=self.config;self.pre=Preprocessor().fit(x);self.unit=y.mean(0);self.baseline=np.median(y,axis=0)
        target=(y[:,1:2]-x[:,23:24])/self.unit[1] if c['origin']=='time' else (y-self.baseline)/self.unit
        labels=(y[:,1:2]-self.baseline[1])/self.unit[1] if c['origin']=='time' else (y-self.baseline)/self.unit
        if not np.isfinite(target).all():raise ValueError('Legal own FIT OOF offset')
        order=np.argsort(self.fit_ids,kind='stable');self.memory_ids=self.fit_ids[order];self.memory_x=x[order].copy();self.memory_y=y[order].copy()
        self.memory_z,self.memory_cat=self.pre.transform(self.memory_x)
        self.memory_target=torch.tensor(labels[order],dtype=DTYPE);ty=torch.tensor(target[order],dtype=DTYPE)
        self.net=Net(len(self.pre.categories),target.shape[1]);rng=np.random.default_rng(seed+91)
        self.panel_orders=[rng.permutation(len(x)) for _ in range(c['evaluation_panels'])]
        initial={n:v.detach().clone() for n,v in self.net.state_dict().items()};self.initial_parameter_sha256=state_hash(initial)
        budget=c['max_steps'] if fixed is None else int(fixed)
        if not 0<=budget<=c['max_steps']:raise ValueError('Frozen epoch')
        checkpoints=set(c['checkpoints']) if fixed is None else {0,budget}
        events=[];curves=[];best=-float('inf');chosen=0;selected=initial
        def record(step):
            nonlocal best,chosen,selected
            self.net.eval()
            with torch.no_grad():values=self.fit_values().detach().numpy()
            p=self.decode(self.memory_x,values)
            q=np.arange(min(c['query_batch'],len(x)//3));s=np.arange(len(q),min(len(x),len(q)+c['context_size']))
            with torch.no_grad():_,aux,diag=self.episode(q,s)
            row=dict(step=step,training=metric(self.memory_y,p),auxiliary=float(aux.detach()),**diag,
                initial_parameter_sha256=self.initial_parameter_sha256,actual_parameter_sha256=state_hash(self.net.state_dict()),
                preprocessing_sha256=self.pre.digest(),FIT_support_queries_disjoint=True,query_labels_masked=True,
                FIT_metric_context_excludes_whole_diagnostic_query_chunk=True,floor_fraction=float(np.mean(p<=1e-6)))
            if fixed is None and selection is not None:
                row['selection']=metric(np.asarray(selection[1]),self.predict(selection[0]));score=row['selection']['score']
            else:score=step
            curves.append(row)
            if score>best:best=score;chosen=step;selected={n:v.detach().clone() for n,v in self.net.state_dict().items()}
        record(0);opt=torch.optim.AdamW(self.net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
        for step in range(1,budget+1):
            order=rng.permutation(len(x));count=min(c['query_batch'],len(x)//3)
            q,s=order[:count],order[count:count+c['context_size']]
            if set(self.memory_ids[q])&set(self.memory_ids[s]):raise ValueError('Self/query support label')
            self.net.train();opt.zero_grad(set_to_none=True);value,aux,diag=self.episode(q,s)
            mae=(value-ty[q]).abs().mean();loss=mae+c['auxiliary_weight']*aux
            if not torch.isfinite(loss):raise ValueError('Nonfinite FIT objective')
            loss.backward()
            def grad(prefix):
                a=[p.grad.flatten() for n,p in self.net.named_parameters() if n.startswith(prefix) and p.grad is not None]
                return float(torch.cat(a).norm()) if a else 0.
            events.append(dict(step=step,FIT_only=True,query_rows=count,support_rows=len(s),support_queries_disjoint=True,
                query_ID_sha256=hashlib.sha256(self.memory_ids[q].tobytes()).hexdigest(),support_ID_sha256=hashlib.sha256(self.memory_ids[s].tobytes()).hexdigest(),
                FIT_loss=float(loss.detach()),FIT_MAE=float(mae.detach()),auxiliary=float(aux.detach()),
                row_attention_gradient_norm=grad('blocks.0.rows'),feature_attention_gradient_norm=grad('blocks.0.fields'),
                thinking_gradient_norm=grad('thinking'),label_gradient_norm=grad('label'),**diag))
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.net.parameters()):raise ValueError('Gradient')
            nn.utils.clip_grad_norm_(self.net.parameters(),2.);opt.step()
            if step in checkpoints or step==budget:record(step)
        self.net.load_state_dict(selected);self.net.eval();self.steps=chosen
        return dict(steps=chosen,parameters=sum(p.numel() for p in self.net.parameters()),curves=curves,stage_events=events)

def create(config):return Model(config)
