"""From-scratch sequential sparse feature attention; FIT-only MAE adaptation.

TabNet primitives: sample masks, multiplicative reuse prior, shared/private GLUs,
summed nonnegative decisions. Row-wise LayerNorm replaces original BatchNorm.
This is a declared small adaptation, not the author's complete implementation.
"""
import hashlib
import math
import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)
DTYPE = torch.float64


def sparsemax(z):
    z = z - z.amax(dim=-1, keepdim=True)
    ordered = z.sort(dim=-1, descending=True).values
    cs = ordered.cumsum(dim=-1)
    k = torch.arange(1, z.shape[-1]+1, dtype=z.dtype, device=z.device)
    count = (ordered > (cs-1)/k).sum(dim=-1, keepdim=True)
    tau = (cs.gather(-1, count-1)-1)/count
    return (z-tau).clamp_min(0)


def state_hash(state):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        h.update(name.encode()); h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def metric(y, p):
    w = np.abs(y-p).sum(axis=0)/np.abs(y).sum(axis=0)
    return dict(wmape_iron=float(w[0]), wmape_time=float(w[1]), score=float(100-50*w.sum()))


class GLU(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.linear = nn.Linear(inputs, 2*width)
        self.norm = nn.LayerNorm(2*width)

    def forward(self, x):
        value, gate = self.norm(self.linear(x)).chunk(2, dim=-1)
        return value*gate.sigmoid()


class Private(nn.Module):
    def __init__(self, width):
        super().__init__(); self.first=GLU(width,width); self.second=GLU(width,width)

    def forward(self, x):
        x=(x+self.first(x))*math.sqrt(.5)
        return (x+self.second(x))*math.sqrt(.5)


class SequentialNet(nn.Module):
    def __init__(self, outputs, mode, width=32, decision=16, steps=3, gamma=1.5):
        super().__init__()
        if mode not in ('uniform','sparse','reuse'): raise ValueError('Mask mode')
        self.mode=mode; self.width=width; self.decision=decision; self.steps=steps; self.gamma=gamma
        self.shared_first=GLU(22,width); self.shared_second=GLU(width,width)
        self.initial_private=Private(width)
        self.private=nn.ModuleList(Private(width) for _ in range(steps))
        self.attention=nn.ModuleList(nn.Sequential(nn.Linear(width-decision,22),nn.LayerNorm(22)) for _ in range(steps))
        self.head=nn.Linear(decision,outputs)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        self.to(dtype=DTYPE)

    def shared(self,x):
        x=self.shared_first(x)
        return (x+self.shared_second(x))*math.sqrt(.5)

    def forward(self,x):
        a=self.initial_private(self.shared(x))[:,self.decision:]
        prior=torch.ones_like(x); decision=torch.zeros((len(x),self.decision),dtype=x.dtype)
        masks=[]; priors=[]; states=[]
        for i in range(self.steps):
            priors.append(prior)
            if self.mode=='uniform': mask=torch.full_like(x,1/22)
            else: mask=sparsemax(prior*self.attention[i](a))
            state=self.private[i](self.shared(mask*x))
            decision=decision+state[:,:self.decision].relu()
            a=state[:,self.decision:]; states.append(a); masks.append(mask)
            if self.mode=='reuse': prior=prior*(self.gamma-mask)
        return self.head(decision),torch.stack(masks),torch.stack(priors),torch.stack(states)


def recommended_configs():
    return [dict(id=f'S_{origin}_{mode}',method='sequential_attention',origin=origin,mode=mode,
                 max_steps=120,checkpoints=[0,20,40,80,120],width=32,decision=16,
                 decision_steps=3,gamma=1.5,lr=.002,weight_decay=.0001,entropy_coefficient=.001)
            for origin in ('time','direct') for mode in ('uniform','sparse','reuse')]


class Model:
    def __init__(self,config): self.config=dict(config)

    def transform(self,x):
        a=np.asarray(x,dtype=float)[:,:22]
        if not np.isfinite(a).all(): raise ValueError('Nonfinite official fields')
        return torch.tensor((a-self.center)/self.scale,dtype=DTYPE)

    def decode(self,x,normalized):
        if self.config['origin']=='time':
            p=np.asarray(x,dtype=float)[:,22:24].copy()
            if not np.isfinite(p).all() or (p<=0).any(): raise ValueError('Illegal parent')
            p[:,1]+=normalized[:,0]*self.unit[1]
        else: p=self.baseline+normalized*self.unit
        return np.maximum(p,1e-6)

    def predict(self,x):
        self.net.eval()
        with torch.no_grad(): value=self.net(self.transform(x))[0].numpy()
        return self.decode(x,value)

    def fit(self,x,y,selection=None,fixed=None,seed=20261002):
        x=np.asarray(x,dtype=float); y=np.asarray(y,dtype=float)
        if x.shape!=(len(y),24) or y.shape!=(len(x),2) or (y<=0).any() or not np.isfinite(y).all():
            raise ValueError('FIT shape/target')
        c=self.config; torch.manual_seed(seed)
        self.center=x[:,:22].mean(0); self.scale=np.maximum(x[:,:22].std(0),1e-8)
        self.unit=y.mean(0); self.baseline=np.median(y,axis=0)
        self.net=SequentialNet(1 if c['origin']=='time' else 2,c['mode'],c['width'],c['decision'],c['decision_steps'],c['gamma'])
        initial={n:v.detach().clone() for n,v in self.net.state_dict().items()}
        self.initial_state_sha256=state_hash(initial)
        self.preprocessing_sha256=hashlib.sha256(self.center.tobytes()+self.scale.tobytes()+self.unit.tobytes()+self.baseline.tobytes()).hexdigest()
        tx=self.transform(x)
        if c['origin']=='time': target=(y[:,1:2]-x[:,23:24])/self.unit[1]
        else: target=(y-self.baseline)/self.unit
        if not np.isfinite(target).all(): raise ValueError('Residual parent nonfinite')
        ty=torch.tensor(target,dtype=DTYPE)
        budget=c['max_steps'] if fixed is None else int(fixed)
        if not 0<=budget<=c['max_steps']: raise ValueError('Frozen step')
        checkpoints=set(c['checkpoints']) if fixed is None else {0,budget}
        with torch.no_grad(): initial_masks=self.net(tx)[1].detach().clone()
        curves=[]; events=[]; best=-float('inf'); chosen=0; selected=initial

        def record(step):
            nonlocal best,chosen,selected
            self.net.eval()
            with torch.no_grad(): z,m,p,a=self.net(tx)
            pred=self.decode(x,z.numpy()); ent=-(m*torch.log(m.clamp_min(1e-12))).sum(-1).mean()
            row=dict(step=step,training=metric(y,pred),normalized_MAE=float((z-ty).abs().mean()),
                mask_entropy=float(ent),mask_support_mean=float((m>0).sum(-1).double().mean()),
                mask_motion_RMS=float((m-initial_masks).square().mean().sqrt()),
                prior_min=float(p.min()),prior_max=float(p.max()),
                feature_state_RMS=float(a.square().mean().sqrt()),
                floor_fraction=float(np.mean(pred<=1e-6)),
                initial_parameter_sha256=self.initial_state_sha256,preprocessing_sha256=self.preprocessing_sha256,
                actual_parameter_sha256=state_hash(self.net.state_dict()),
                parameters_RMS_motion=float(torch.cat([(v-initial[n]).flatten() for n,v in self.net.state_dict().items()]).square().mean().sqrt()))
            # A frozen refit never indexes, evaluates, or unpacks selection.
            if fixed is None and selection is not None:
                row['selection']=metric(np.asarray(selection[1]),self.predict(selection[0]))
                score=row['selection']['score']
            else: score=step
            curves.append(row)
            if score>best:
                best=score; chosen=step; selected={n:v.detach().clone() for n,v in self.net.state_dict().items()}

        record(0)
        opt=torch.optim.AdamW(self.net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
        for step in range(1,budget+1):
            self.net.train(); opt.zero_grad(set_to_none=True)
            z,m,p,_=self.net(tx)
            mae=(z-ty).abs().mean(); ent=-(m*torch.log(m.clamp_min(1e-12))).sum(-1).mean()
            loss=mae+c['entropy_coefficient']*ent
            if not torch.isfinite(loss): raise ValueError('Nonfinite objective')
            loss.backward()
            def gn(prefix):
                vs=[v.grad.flatten() for n,v in self.net.named_parameters() if n.startswith(prefix) and v.grad is not None]
                return float(torch.cat(vs).norm()) if vs else 0.
            event=dict(step=step,FIT_only=True,FIT_loss=float(loss.detach()),FIT_normalized_MAE=float(mae.detach()),
                entropy=float(ent.detach()),mask_gradient_norm=gn('attention'),head_gradient_norm=gn('head'),shared_gradient_norm=gn('shared'),
                actual_FIT_rows=len(x),gradient_clipped=False)
            if any(v.grad is not None and not torch.isfinite(v.grad).all() for v in self.net.parameters()): raise ValueError('Nonfinite gradient')
            opt.step(); events.append(event)
            if step in checkpoints or step==budget: record(step)
        self.net.load_state_dict(selected); self.net.eval(); self.steps=chosen
        return dict(steps=chosen,parameters=sum(v.numel() for v in self.net.parameters()),curves=curves,stage_events=events)


def create(config): return Model(config)
