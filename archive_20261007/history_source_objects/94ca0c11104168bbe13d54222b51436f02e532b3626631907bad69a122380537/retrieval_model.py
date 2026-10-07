"""FIT-only shared-key retrieval. No external weights; IDs only exclude self/ties."""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='1'
import copy
import hashlib
import numpy as np
import torch
from torch import nn
from common import metric

torch.set_num_threads(1)
DTYPE=torch.float64


def state_hash(state):
    h=hashlib.sha256()
    for key,value in sorted(state.items()):
        h.update(key.encode());h.update(value.detach().cpu().numpy().tobytes())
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
        z=torch.tensor((a[:,:21]-self.center)/self.scale,dtype=DTYPE)
        code=np.full(len(a),len(self.categories),dtype=int)
        for i,c in enumerate(self.categories):code[a[:,21]==c]=i
        cat=torch.nn.functional.one_hot(torch.tensor(code),len(self.categories)+1).to(DTYPE)
        return z,cat

    def digest(self):
        return hashlib.sha256(self.center.tobytes()+self.scale.tobytes()+self.categories.tobytes()).hexdigest()


def nearest(q,k,query_ids,memory_ids,size):
    """Exact L2, canonical ID tie order. No label or differentiable index input."""
    if len(memory_ids)<2:raise ValueError('Memory too small')
    with torch.no_grad():
        distance=(q[:,None,:]-k[None,:,:]).square().sum(-1)
        if query_ids is not None:
            mask=np.asarray(query_ids)[:,None]==np.asarray(memory_ids)[None,:]
            distance.masked_fill_(torch.tensor(mask),float('inf'))
        size=min(int(size),len(memory_ids)-1)
        index=torch.argsort(distance,dim=1,stable=True)[:,:size]
        if not torch.isfinite(distance.gather(1,index)).all():raise ValueError('Insufficient legal memory')
    return index


class Net(nn.Module):
    def __init__(self,n_categories,outputs,pc=False):
        super().__init__();self.pc=pc
        self.encoder=nn.Sequential(nn.Linear(21+n_categories+1,32,dtype=DTYPE),nn.GELU(),nn.Linear(32,32,dtype=DTYPE),nn.GELU())
        self.decoder=nn.Linear(32,21,dtype=DTYPE)
        self.key=nn.Linear(32,16,bias=False,dtype=DTYPE)
        self.label=nn.Linear(outputs,32,dtype=DTYPE)
        self.difference=nn.Sequential(nn.Linear(16,32,dtype=DTYPE),nn.GELU(),nn.Linear(32,32,bias=False,dtype=DTYPE))
        nn.init.zeros_(self.difference[-1].weight)
        self.predictor=nn.Sequential(nn.Linear(32,64,dtype=DTYPE),nn.GELU(),nn.Linear(64,32,dtype=DTYPE),nn.GELU())
        self.head=nn.Linear(32,outputs,dtype=DTYPE)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)

    def encode(self,z,category):
        h=self.encoder(torch.cat([z,category],dim=1));initial=h
        aux=(self.decoder(h)-z).square().mean()
        before=.5*(self.decoder(h)-z).square().sum(-1);after=before
        if self.pc:
            with torch.enable_grad():
                if not h.requires_grad:h=h.detach().requires_grad_(True)
                eta=.25/(1+self.decoder.weight.detach().square().sum())
                for _ in range(2):
                    energy=.5*(self.decoder(h)-z).square().sum()
                    gradient=torch.autograd.grad(energy,h,create_graph=self.training)[0]
                    h=h-eta*gradient
                after=.5*(self.decoder(h)-z).square().sum(-1)
        return h,self.key(h),aux,dict(state_RMS=float((h-initial).detach().square().mean().sqrt()),
            energy_before=float(before.detach().mean()),energy_after=float(after.detach().mean()))


def recommended_configs():
    rows=[]
    for origin in ('time','direct'):
        for mechanism in ('input_only','fixed_label','dynamic_label','dynamic_difference','dynamic_difference_pc'):
            rows.append(dict(id=f'R_{origin}_{mechanism}',method='learned_retrieval',origin=origin,
                mechanism=mechanism,max_steps=120,checkpoints=[0,20,40,80,120],lr=.002,
                weight_decay=.0001,auxiliary_weight=.01,context_size=32,line='learned_retrieval'))
    return rows


class Model:
    def __init__(self,config):self.config=dict(config)

    def bind_ids(self,fit_ids,query_ids):
        fit_ids=np.asarray(fit_ids).copy();query_ids=np.asarray(query_ids).copy()
        if len(set(fit_ids.tolist()))!=len(fit_ids) or len(set(query_ids.tolist()))!=len(query_ids):raise ValueError('Duplicate actual IDs')
        if set(fit_ids.tolist())&set(query_ids.tolist()):raise ValueError('Actual FIT/query overlap')
        self.fit_ids=fit_ids;self.query_ids=query_ids

    def decode(self,x,value):
        if self.config['origin']=='time':
            p=np.asarray(x,float)[:,22:24].copy()
            if not np.isfinite(p).all() or (p<=0).any():raise ValueError('Illegal lawful parent')
            p[:,1]=np.maximum(p[:,1]+value[:,0]*self.unit[1],1e-6);return p
        return np.maximum(self.baseline+value*self.unit,1e-6)

    def forward(self,x,ids=None):
        z,cat=self.pre.transform(x)
        h,key,aux,pc=self.net.encode(z,cat)
        mh,mk,maux,mpc=self.net.encode(self.memory_z,self.memory_cat)
        fixed=self.config['mechanism']=='fixed_label'
        if fixed:
            with torch.no_grad():rh,rk,_,_=self.reference.encode(z,cat)
        else:rk=key
        source_key=self.initial_memory_key if fixed else mk
        predictions=[];indices=[];entropies=[];corrections=[]
        for start in range(0,len(x),128):
            stop=min(start+128,len(x));qi=None if ids is None else np.asarray(ids)[start:stop]
            index=nearest(rk[start:stop],source_key,qi,self.memory_ids,self.config['context_size'])
            indices.append(index)
            if self.config['mechanism']=='input_only':
                context=h[start:stop]*0;entropy=key[start:stop,0]*0;corr=context
            else:
                delta=key[start:stop,None,:]-mk[index]
                probability=(-delta.square().sum(-1)).softmax(-1)
                values=self.net.label(self.memory_target[index])
                correction=self.net.difference(delta)
                if self.config['mechanism'] in ('dynamic_difference','dynamic_difference_pc'):values=values+correction
                context=(probability[:,:,None]*values).sum(1)
                entropy=-(probability*probability.clamp_min(1e-12).log()).sum(1)
                corr=(probability[:,:,None]*correction).sum(1)
            predictions.append(self.net.head(self.net.predictor(h[start:stop]+context)))
            entropies.append(entropy.detach());corrections.append(corr.detach())
        diagnostic=dict(query_state_RMS=pc['state_RMS'],memory_state_RMS=mpc['state_RMS'],
            energy_before=pc['energy_before'],energy_after=pc['energy_after'],
            key_RMS=float(key.detach().square().mean().sqrt()),
            entropy=float(torch.cat(entropies).mean()),
            key_difference_value_RMS=float(torch.cat(corrections).square().mean().sqrt()))
        return torch.cat(predictions),.5*(aux+maux),torch.cat(indices),diagnostic

    def predict(self,x):
        self.net.eval()
        with torch.no_grad():value=self.forward(x)[0].detach().numpy()
        return self.decode(x,value)

    def fit(self,x,y,selection=None,fixed=None,seed=20261002):
        x=np.asarray(x,float);y=np.asarray(y,float)
        if not hasattr(self,'fit_ids') or len(self.fit_ids)!=len(x):raise ValueError('Actual row roles required')
        if x.shape!=(len(y),24) or y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any():raise ValueError('FIT data')
        if fixed is None and selection is not None and len(selection[0])!=len(self.query_ids):raise ValueError('Selection role shape')
        torch.manual_seed(seed);c=self.config
        self.pre=Preprocessor().fit(x);self.unit=y.mean(0);self.baseline=np.median(y,axis=0)
        target=(y[:,1:2]-x[:,23:24])/self.unit[1] if c['origin']=='time' else (y-self.baseline)/self.unit
        if not np.isfinite(target).all():raise ValueError('Legal FIT residual')
        order=np.argsort(self.fit_ids,kind='stable');self.memory_ids=self.fit_ids[order]
        self.memory_z,self.memory_cat=self.pre.transform(x[order]);self.memory_target=torch.tensor(target[order],dtype=DTYPE)
        self.net=Net(len(self.pre.categories),target.shape[1],c['mechanism']=='dynamic_difference_pc')
        self.reference=copy.deepcopy(self.net).eval()
        for parameter in self.reference.parameters():parameter.requires_grad_(False)
        with torch.no_grad():self.initial_memory_key=self.reference.encode(self.memory_z,self.memory_cat)[1].detach()
        initial={n:v.detach().clone() for n,v in self.net.state_dict().items()}
        self.initial_parameter_sha256=state_hash(initial);self.preprocessing_sha256=self.pre.digest()
        ty=torch.tensor(target,dtype=DTYPE)
        budget=c['max_steps'] if fixed is None else int(fixed)
        if not 0<=budget<=c['max_steps']:raise ValueError('Frozen checkpoint')
        checkpoints=set(c['checkpoints']) if fixed is None else {0,budget}
        curves=[];events=[];best=-float('inf');chosen=0;selected=initial;initial_index=None

        def record(step):
            nonlocal best,chosen,selected,initial_index
            self.net.eval()
            with torch.no_grad():v,aux,index,diag=self.forward(x,self.fit_ids)
            if initial_index is None:initial_index=index.clone()
            turnover=float((index!=initial_index).to(DTYPE).mean())
            set_turnover=1-float((index[:,:,None]==initial_index[:,None,:]).any(-1).to(DTYPE).mean())
            self_labels=np.asarray(self.memory_ids)[index.numpy()]==self.fit_ids[:,None]
            if self_labels.any():raise ValueError('Self label in FIT inference')
            pred=self.decode(x,v.detach().numpy())
            row=dict(step=step,training=metric(y,pred),normalized_MAE=float((v.detach()-ty).abs().mean()),
                auxiliary=float(aux.detach()),**diag,neighbor_position_turnover=turnover,
                neighbor_set_turnover=set_turnover,
                memory_index_sha256=hashlib.sha256(index.numpy().tobytes()).hexdigest(),
                initial_parameter_sha256=self.initial_parameter_sha256,actual_parameter_sha256=state_hash(self.net.state_dict()),
                preprocessing_sha256=self.preprocessing_sha256,memory_rows=len(self.memory_ids),
                FIT_self_label_excluded=True,raw22_label_free_keys=True,floor_fraction=float(np.mean(pred<=1e-6)))
            if fixed is None and selection is not None:
                row['selection']=metric(np.asarray(selection[1]),self.predict(selection[0]));score=row['selection']['score']
            else:score=step
            curves.append(row)
            if score>best:
                best=score;chosen=step;selected={n:v.detach().clone() for n,v in self.net.state_dict().items()}

        record(0)
        opt=torch.optim.AdamW(self.net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
        for step in range(1,budget+1):
            self.net.train();opt.zero_grad(set_to_none=True)
            value,aux,index,diag=self.forward(x,self.fit_ids)
            mae=(value-ty).abs().mean();loss=mae+c['auxiliary_weight']*aux
            if not torch.isfinite(loss):raise ValueError('Nonfinite FIT objective')
            loss.backward()
            def grad(prefix):
                parts=[p.grad.flatten() for n,p in self.net.named_parameters() if n.startswith(prefix) and p.grad is not None]
                return float(torch.cat(parts).norm()) if parts else 0.
            events.append(dict(step=step,FIT_only=True,actual_FIT_rows=len(x),FIT_loss=float(loss.detach()),
                FIT_MAE=float(mae.detach()),auxiliary=float(aux.detach()),key_gradient_norm=grad('key'),
                encoder_gradient_norm=grad('encoder'),difference_gradient_norm=grad('difference'),
                label_gradient_norm=grad('label'),memory_index_sha256=hashlib.sha256(index.numpy().tobytes()).hexdigest(),**diag))
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.net.parameters()):raise ValueError('Nonfinite gradient')
            opt.step()
            if step in checkpoints or step==budget:record(step)
        self.net.load_state_dict(selected);self.net.eval();self.steps=chosen
        return dict(steps=chosen,parameters=sum(p.numel() for p in self.net.parameters()),curves=curves,stage_events=events)


def create(config):return Model(config)
