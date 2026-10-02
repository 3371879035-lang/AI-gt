"""FIT-only trainable numerical embeddings, with paired latent-PC controls.

Borrow periodic per-field encoding from Gorishniy et al. (2022), Sec3.3.
No external weights/data. Category has a FIT vocabulary; query never fits stats.
"""
import math
import hashlib
import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)
DTYPE = torch.float64


def metric(y, p):
    w=np.abs(np.asarray(y)-np.asarray(p)).sum(0)/np.abs(y).sum(0)
    return dict(wmape_iron=float(w[0]),wmape_time=float(w[1]),score=float(100-50*w.sum()))


def state_hash(state):
    h=hashlib.sha256()
    for name,value in sorted(state.items()):
        h.update(name.encode());h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


class Preprocessor:
    def fit(self, x):
        a=np.asarray(x,dtype=float)[:,:22]
        if not np.isfinite(a).all():raise ValueError('Nonfinite official FIT features')
        self.center=a[:,:21].mean(0)
        self.scale=np.maximum(a[:,:21].std(0),1e-8)
        self.categories=np.unique(a[:,21])
        return self

    def transform(self, x):
        a=np.asarray(x,dtype=float)[:,:22]
        if a.shape[1]!=22 or not np.isfinite(a).all():raise ValueError('Official fields')
        z=torch.tensor((a[:,:21]-self.center)/self.scale,dtype=DTYPE)
        idx=np.searchsorted(self.categories,a[:,21])
        clipped=np.minimum(idx,len(self.categories)-1)
        known=(idx<len(self.categories))&(self.categories[clipped]==a[:,21])
        cat=torch.tensor(np.where(known,idx,len(self.categories)),dtype=torch.long)
        return z,cat

    def digest(self):
        return hashlib.sha256(self.center.tobytes()+self.scale.tobytes()+self.categories.tobytes()).hexdigest()


class FieldEmbedding(nn.Module):
    def __init__(self, n_categories, mode, fields=21, frequencies=4, width=8, sigma=.1):
        super().__init__()
        if mode not in ('affine','fixed_periodic','learned_periodic'):raise ValueError('Representation')
        self.mode=mode;self.fields=fields;self.width=width
        # Always construct the same frequency tensor, including affine control,
        # to keep downstream random initialization common within one backbone.
        self.frequency=nn.Parameter(torch.randn(fields,frequencies,dtype=DTYPE)*sigma,
                                    requires_grad=mode=='learned_periodic')
        self.weight=nn.Parameter(torch.empty(fields,2*frequencies,width,dtype=DTYPE))
        nn.init.uniform_(self.weight,-1/math.sqrt(2*frequencies),1/math.sqrt(2*frequencies))
        self.bias=nn.Parameter(torch.empty(fields,width,dtype=DTYPE))
        nn.init.uniform_(self.bias,-1/math.sqrt(2*frequencies),1/math.sqrt(2*frequencies))
        self.affine=nn.Parameter(torch.empty(fields,width,dtype=DTYPE),requires_grad=mode=='affine')
        nn.init.uniform_(self.affine,-1.,1.)
        self.category=nn.Embedding(n_categories+1,width,dtype=DTYPE)

    def continuous(self,z):
        if self.mode=='affine':h=z[:,:,None]*self.affine+self.bias
        else:
            v=2*math.pi*z[:,:,None]*self.frequency
            u=torch.cat([v.cos(),v.sin()],dim=-1)
            h=torch.einsum('nfk,fkd->nfd',u,self.weight)+self.bias
        return h.relu()

    def forward(self,z,category):
        return torch.cat([self.continuous(z),self.category(category)[:,None,:]],dim=1)


class Net(nn.Module):
    def __init__(self,n_categories,outputs,representation,backbone):
        super().__init__()
        if backbone not in ('mlp','attention','attention_pc'):raise ValueError('Backbone')
        self.backbone=backbone
        self.embedding=FieldEmbedding(n_categories,representation)
        self.attention=nn.MultiheadAttention(8,2,batch_first=True,dtype=DTYPE)
        self.norm=nn.LayerNorm(8,dtype=DTYPE)
        self.ff=nn.Sequential(nn.Linear(8,16,dtype=DTYPE),nn.GELU(),nn.Linear(16,8,dtype=DTYPE))
        self.norm2=nn.LayerNorm(8,dtype=DTYPE)
        self.encoder=nn.Sequential(nn.Linear(22*8,64,dtype=DTYPE),nn.GELU(),nn.Linear(64,32,dtype=DTYPE),nn.GELU())
        self.decoder=nn.Linear(32,21,dtype=DTYPE)
        self.head=nn.Linear(32,outputs,dtype=DTYPE)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)

    def correct(self,h,z,steps=2):
        # A linear decoder gives a quadratic energy. This step is bounded by
        # the decoder's Frobenius-norm Lipschitz bound, not tuned on query truth.
        with torch.enable_grad():
            if not h.requires_grad:h=h.detach().requires_grad_(True)
            energy0=.5*(self.decoder(h)-z).square().sum(-1)
            eta=.25/(1+self.decoder.weight.detach().square().sum())
            for _ in range(steps):
                energy=.5*(self.decoder(h)-z).square().sum()
                gradient=torch.autograd.grad(energy,h,create_graph=self.training)[0]
                h=h-eta*gradient
            energy1=.5*(self.decoder(h)-z).square().sum(-1)
        return h,energy0,energy1

    def forward(self,z,category):
        token=self.embedding(z,category)
        if self.backbone!='mlp':
            a=self.attention(token,token,token,need_weights=False)[0]
            token=self.norm(token+a);token=self.norm2(token+self.ff(token))
        h=self.encoder(token.flatten(1));initial=h
        recon=(self.decoder(h)-z).square().mean()
        before=.5*(self.decoder(h)-z).square().sum(-1)
        after=before
        if self.backbone=='attention_pc':h,before,after=self.correct(h,z)
        value=self.head(h)
        diagnostics=dict(latent_RMS=float(h.detach().square().mean().sqrt()),
                         state_update_RMS=float((h-initial).detach().square().mean().sqrt()),
                         reconstruction_energy_before=float(before.detach().mean()),
                         reconstruction_energy_after=float(after.detach().mean()),
                         token_RMS=float(token.detach().square().mean().sqrt()))
        # Identical auxiliary feature exposure for attention and attention-PC;
        # a gain cannot be attributed merely to PC receiving extra FIT targets.
        auxiliary=recon if self.backbone!='mlp' else recon*0
        return value,auxiliary,diagnostics


def recommended_configs():
    result=[]
    for origin in ('time','direct'):
        for rep in ('affine','fixed_periodic','learned_periodic'):
            result.append(dict(id=f'E_{origin}_{rep}_mlp',method='numerical_embedding',origin=origin,
                               representation=rep,backbone='mlp',max_steps=120,
                               checkpoints=[0,20,40,80,120],lr=.002,weight_decay=.0001,
                               auxiliary_weight=.01,line='numerical_embedding'))
        for backbone in ('attention','attention_pc'):
            result.append(dict(id=f'E_{origin}_learned_periodic_{backbone}',method='numerical_embedding',origin=origin,
                               representation='learned_periodic',backbone=backbone,max_steps=120,
                               checkpoints=[0,20,40,80,120],lr=.002,weight_decay=.0001,
                               auxiliary_weight=.01,line='numerical_embedding'))
    return result


class Model:
    def __init__(self,config):self.config=dict(config)

    def decode(self,x,value):
        if self.config['origin']=='time':
            p=np.asarray(x,dtype=float)[:,22:24].copy()
            if not np.isfinite(p).all() or (p<=0).any():raise ValueError('Illegal lawful parent')
            p[:,1]+=value[:,0]*self.unit[1]
            p[:,1]=np.maximum(p[:,1],1e-6)
            return p
        return np.maximum(self.baseline+value*self.unit,1e-6)

    def predict(self,x):
        self.net.eval()
        with torch.no_grad():value=self.net(*self.pre.transform(x))[0].detach().numpy()
        return self.decode(x,value)

    def fit(self,x,y,selection=None,fixed=None,seed=20261002):
        x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
        if x.shape!=(len(y),24) or y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any():
            raise ValueError('Official FIT shape/targets')
        c=self.config;torch.manual_seed(seed)
        self.pre=Preprocessor().fit(x);self.unit=y.mean(0);self.baseline=np.median(y,axis=0)
        self.net=Net(len(self.pre.categories),1 if c['origin']=='time' else 2,c['representation'],c['backbone'])
        initial={n:v.detach().clone() for n,v in self.net.state_dict().items()}
        self.initial_parameter_sha256=state_hash(initial)
        self.preprocessing_sha256=self.pre.digest()
        tz,tc=self.pre.transform(x)
        target=(y[:,1:2]-x[:,23:24])/self.unit[1] if c['origin']=='time' else (y-self.baseline)/self.unit
        if not np.isfinite(target).all():raise ValueError('FIT residual parent')
        ty=torch.tensor(target,dtype=DTYPE)
        budget=c['max_steps'] if fixed is None else int(fixed)
        if not 0<=budget<=c['max_steps']:raise ValueError('Frozen checkpoint')
        checkpoints=set(c['checkpoints']) if fixed is None else {0,budget}
        curves=[];events=[];best=-float('inf');chosen=0;selected=initial

        def record(step):
            nonlocal best,chosen,selected
            self.net.eval()
            with torch.no_grad():v,aux,diagnostic=self.net(tz,tc)
            pred=self.decode(x,v.detach().numpy())
            freq=self.net.embedding.frequency
            row=dict(step=step,training=metric(y,pred),normalized_MAE=float((v.detach()-ty).abs().mean()),
                     auxiliary_reconstruction=float(aux.detach()),**diagnostic,
                     frequency_RMS=float(freq.detach().square().mean().sqrt()),
                     frequency_RMS_motion=float((freq.detach()-initial['embedding.frequency']).square().mean().sqrt()),
                     initial_parameter_sha256=self.initial_parameter_sha256,actual_parameter_sha256=state_hash(self.net.state_dict()),
                     preprocessing_sha256=self.preprocessing_sha256,category_unknown_index=len(self.pre.categories),
                     floor_fraction=float(np.mean(pred<=1e-6)),
                     representation=c['representation'],backbone=c['backbone'])
            if fixed is None and selection is not None:
                row['selection']=metric(np.asarray(selection[1]),self.predict(selection[0]));score=row['selection']['score']
            else:score=step
            curves.append(row)
            if score>best:
                best=score;chosen=step;selected={n:v.detach().clone() for n,v in self.net.state_dict().items()}

        record(0)
        opt=torch.optim.AdamW([p for p in self.net.parameters() if p.requires_grad],lr=c['lr'],weight_decay=c['weight_decay'])
        for step in range(1,budget+1):
            self.net.train();opt.zero_grad(set_to_none=True)
            value,aux,diagnostic=self.net(tz,tc)
            mae=(value-ty).abs().mean();loss=mae+c['auxiliary_weight']*aux
            if not torch.isfinite(loss):raise ValueError('Nonfinite FIT loss')
            loss.backward()
            def grad(prefix):
                a=[p.grad.flatten() for n,p in self.net.named_parameters() if n.startswith(prefix) and p.grad is not None]
                return float(torch.cat(a).norm()) if a else 0.
            event=dict(step=step,FIT_only=True,actual_FIT_rows=len(x),FIT_loss=float(loss.detach()),
                       FIT_MAE=float(mae.detach()),auxiliary=float(aux.detach()),
                       frequency_gradient_norm=grad('embedding.frequency'),embedding_gradient_norm=grad('embedding'),
                       attention_gradient_norm=grad('attention'),encoder_gradient_norm=grad('encoder'),**diagnostic)
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.net.parameters()):
                raise ValueError('Nonfinite FIT gradient')
            opt.step();events.append(event)
            if step in checkpoints or step==budget:record(step)
        self.net.load_state_dict(selected);self.net.eval();self.steps=chosen
        return dict(steps=chosen,parameters=sum(p.numel() for p in self.net.parameters()),curves=curves,stage_events=events)


def create(config):return Model(config)
