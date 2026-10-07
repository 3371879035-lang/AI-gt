"""FIT population channel normalization with separate masked-input streams.

Shares actual V25 linear/affine initialization. This is not ghost BatchNorm:
every population statistic comes from the entire own FIT, without EMA. Current
weights are FIT-recalibrated before checkpoint inference. Query is always eval.
"""
import math
import hashlib
import numpy as np
import torch
from torch import nn
import sequential_model as base

DTYPE=base.DTYPE
torch.set_num_threads(1)


def parameter_hash(net):
    return base.state_hash(dict(net.named_parameters()))


class PopulationNorm(nn.Module):
    def __init__(self,old,streams=1,eps=1e-5):
        super().__init__();self.streams=streams;self.eps=eps
        self.weight=old.weight;self.bias=old.bias
        width=len(old.weight)
        self.register_buffer('means',torch.zeros(streams,width,dtype=DTYPE))
        self.register_buffer('variances',torch.ones(streams,width,dtype=DTYPE))
        self.register_buffer('FIT_rows',torch.zeros(streams,dtype=torch.int64))

    def forward(self,x,stream=0):
        if not 0<=stream<self.streams:raise ValueError('Normalization stream')
        if self.training:
            mean=x.mean(0);variance=(x-mean).square().mean(0)
            with torch.no_grad():
                self.means[stream].copy_(mean);self.variances[stream].copy_(variance)
                self.FIT_rows[stream]=len(x)
        else:
            if self.FIT_rows[stream]<=0:raise ValueError('FIT statistics not calibrated')
            mean=self.means[stream];variance=self.variances[stream]
        return (x-mean)/torch.sqrt(variance+self.eps)*self.weight+self.bias


class ChannelGLU(nn.Module):
    def __init__(self,old,streams=1):
        super().__init__();self.linear=old.linear;self.norm=PopulationNorm(old.norm,streams)

    def forward(self,x,stream=0):
        value,gate=self.norm(self.linear(x),stream).chunk(2,dim=-1)
        return value*gate.sigmoid()


class Private(nn.Module):
    def __init__(self,old):
        super().__init__();self.first=ChannelGLU(old.first);self.second=ChannelGLU(old.second)

    def forward(self,x):
        x=(x+self.first(x))*math.sqrt(.5)
        return (x+self.second(x))*math.sqrt(.5)


class ChannelNet(nn.Module):
    def __init__(self,outputs,mode,scheme,width=32,decision=16,steps=3,gamma=1.5):
        super().__init__()
        if scheme not in ('processing','all'):raise ValueError('Declared normalization scheme')
        old=base.SequentialNet(outputs,mode,width,decision,steps,gamma)
        self.initial_parameter_sha256=parameter_hash(old)
        self.mode=mode;self.width=width;self.decision=decision;self.steps=steps;self.gamma=gamma;self.scheme=scheme
        # Only one linear tensor per shared layer, but four separate populations.
        self.shared_first=ChannelGLU(old.shared_first,steps+1)
        self.shared_second=ChannelGLU(old.shared_second,steps+1)
        self.initial_private=Private(old.initial_private)
        self.private=nn.ModuleList(Private(p) for p in old.private)
        self.attention=old.attention
        if scheme=='all':
            self.attention=nn.ModuleList(nn.Sequential(a[0],PopulationNorm(a[1])) for a in old.attention)
        self.head=old.head;self.to(dtype=DTYPE)
        if parameter_hash(self)!=self.initial_parameter_sha256:raise ValueError('Actual common initialization changed')

    def shared(self,x,stream):
        x=self.shared_first(x,stream)
        return (x+self.shared_second(x,stream))*math.sqrt(.5)

    def forward(self,x):
        a=self.initial_private(self.shared(x,0))[:,self.decision:]
        prior=torch.ones_like(x);decision=torch.zeros((len(x),self.decision),dtype=x.dtype)
        masks=[];priors=[];states=[]
        for i in range(self.steps):
            priors.append(prior)
            mask=torch.full_like(x,1/22) if self.mode=='uniform' else base.sparsemax(prior*self.attention[i](a))
            state=self.private[i](self.shared(mask*x,i+1))
            decision=decision+state[:,:self.decision].relu()
            a=state[:,self.decision:];states.append(a);masks.append(mask)
            if self.mode=='reuse':prior=prior*(self.gamma-mask)
        return self.head(decision),torch.stack(masks),torch.stack(priors),torch.stack(states)

    def recalibrate(self,FIT_x):
        self.train()
        with torch.no_grad():self(FIT_x)
        self.eval()

    def statistics_summary(self):
        norms=[n for n in self.modules() if isinstance(n,PopulationNorm)]
        first=self.shared_first.norm
        return dict(population_modules=len(norms),population_streams=sum(n.streams for n in norms),
            minimum_calibration_rows=int(min(n.FIT_rows.min() for n in norms if (n.FIT_rows>0).any())),
            shared_initial_masked_mean_difference_RMS=float((first.means[1:]-first.means[:1]).square().mean().sqrt()),
            shared_initial_masked_variance_difference_RMS=float((first.variances[1:]-first.variances[:1]).square().mean().sqrt()),
            all_buffers_from_FIT=True,query_statistics_used=False)


def recommended_configs():
    result=[]
    for origin in ('time','direct'):
        for mode,scheme in [('uniform','processing'),('sparse','processing'),('sparse','all')]:
            c=next(c for c in base.recommended_configs() if c['id']==f'S_{origin}_{mode}')
            c=dict(c,id=f'N_{origin}_{mode}_{scheme}',method='channel_normalization',scheme=scheme)
            result.append(c)
    return result


class Model(base.Model):
    def fit(self,x,y,selection=None,fixed=None,seed=20261002):
        x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
        if x.shape!=(len(y),24) or y.shape!=(len(x),2) or (y<=0).any() or not np.isfinite(y).all():raise ValueError('FIT shape/target')
        c=self.config;torch.manual_seed(seed)
        self.center=x[:,:22].mean(0);self.scale=np.maximum(x[:,:22].std(0),1e-8)
        self.unit=y.mean(0);self.baseline=np.median(y,axis=0)
        self.net=ChannelNet(1 if c['origin']=='time' else 2,c['mode'],c['scheme'],c['width'],c['decision'],c['decision_steps'],c['gamma'])
        self.initial_state_sha256=self.net.initial_parameter_sha256
        initial={n:v.detach().clone() for n,v in self.net.named_parameters()}
        self.preprocessing_sha256=hashlib.sha256(self.center.tobytes()+self.scale.tobytes()+self.unit.tobytes()+self.baseline.tobytes()).hexdigest()
        tx=self.transform(x)
        target=(y[:,1:2]-x[:,23:24])/self.unit[1] if c['origin']=='time' else (y-self.baseline)/self.unit
        if not np.isfinite(target).all():raise ValueError('Residual parent nonfinite')
        ty=torch.tensor(target,dtype=DTYPE)
        budget=c['max_steps'] if fixed is None else int(fixed)
        if not 0<=budget<=c['max_steps']:raise ValueError('Frozen step')
        checkpoints=set(c['checkpoints']) if fixed is None else {0,budget}
        self.net.recalibrate(tx)
        with torch.no_grad():initial_masks=self.net(tx)[1].detach().clone()
        curves=[];events=[];best=-float('inf');chosen=0;selected=None

        def record(step):
            nonlocal best,chosen,selected
            before=parameter_hash(self.net);self.net.recalibrate(tx)
            if before!=parameter_hash(self.net):raise ValueError('Calibration changed optimized parameters')
            with torch.no_grad():z,m,p,a=self.net(tx)
            pred=self.decode(x,z.numpy());ent=-(m*torch.log(m.clamp_min(1e-12))).sum(-1).mean()
            row=dict(step=step,training=base.metric(y,pred),normalized_MAE=float((z-ty).abs().mean()),
                mask_entropy=float(ent),mask_support_mean=float((m>0).sum(-1).double().mean()),
                mask_motion_RMS=float((m-initial_masks).square().mean().sqrt()),prior_min=float(p.min()),prior_max=float(p.max()),
                feature_state_RMS=float(a.square().mean().sqrt()),floor_fraction=float(np.mean(pred<=1e-6)),
                initial_parameter_sha256=self.initial_state_sha256,preprocessing_sha256=self.preprocessing_sha256,
                actual_parameter_sha256=parameter_hash(self.net),actual_state_sha256=base.state_hash(self.net.state_dict()),
                parameters_RMS_motion=float(torch.cat([(v.detach()-initial[n]).flatten() for n,v in self.net.named_parameters()]).square().mean().sqrt()),
                normalization=self.net.statistics_summary(),FIT_recalibration_parameters_unchanged=True)
            if fixed is None and selection is not None:
                row['selection']=base.metric(np.asarray(selection[1]),self.predict(selection[0]));score=row['selection']['score']
            else:score=step
            curves.append(row)
            if score>best:
                best=score;chosen=step;selected={n:v.detach().clone() for n,v in self.net.state_dict().items()}

        record(0);opt=torch.optim.AdamW(self.net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
        for step in range(1,budget+1):
            self.net.train();opt.zero_grad(set_to_none=True)
            z,m,p,_=self.net(tx);mae=(z-ty).abs().mean();ent=-(m*torch.log(m.clamp_min(1e-12))).sum(-1).mean()
            loss=mae+c['entropy_coefficient']*ent
            if not torch.isfinite(loss):raise ValueError('Nonfinite objective')
            loss.backward()
            def gn(prefix):
                vs=[v.grad.flatten() for n,v in self.net.named_parameters() if n.startswith(prefix) and v.grad is not None]
                return float(torch.cat(vs).norm()) if vs else 0.
            event=dict(step=step,FIT_only=True,FIT_loss=float(loss.detach()),FIT_normalized_MAE=float(mae.detach()),
                entropy=float(ent.detach()),mask_gradient_norm=gn('attention'),head_gradient_norm=gn('head'),shared_gradient_norm=gn('shared'),
                actual_FIT_rows=len(x),gradient_clipped=False,normalization_scheme=c['scheme'])
            if any(v.grad is not None and not torch.isfinite(v.grad).all() for v in self.net.parameters()):raise ValueError('Nonfinite gradient')
            opt.step();events.append(event)
            if step in checkpoints or step==budget:record(step)
        self.net.load_state_dict(selected);self.net.eval();self.steps=chosen
        return dict(steps=chosen,parameters=sum(v.numel() for v in self.net.parameters()),curves=curves,stage_events=events)


def create(config):return Model(config)
