"""W07b conditional component mixer with optional target-risk predictive coding.

The confirmed zero-step mixer is unchanged from g01/g02.  A g03 risk-PC child
adds a separate risk estimator trained only on training labels to predict each
frozen component's scale-free absolute error from inference-available context.
At inference no target is accepted: PC can only move bounded mixture logits to
lower predicted component risk while remaining anchored to the confirmed prior.
"""
import numpy as np
import torch
from torch import nn

BASE_WEIGHTS = (0.35, 0.15, 0.50)
RISK_LOG_CLIP = 0.08


def _validate_components(c, parent):
    c=np.asarray(c,float);p=np.asarray(parent,float)
    if c.ndim!=2 or c.shape[1]!=3 or p.shape!=(len(c),):raise ValueError('Expected [n,3] components and [n] parent')
    if not np.isfinite(c).all() or not np.isfinite(p).all() or (c<=0).any() or (p<=0).any():raise ValueError('Bad mixture inputs')
    expected=c@np.asarray(BASE_WEIGHTS,float)
    if not np.allclose(expected,p,rtol=0,atol=2e-5):raise ValueError('Components do not reconstruct W07b parent')
    return c,p


class ConditionalMixerPC(nn.Module):
    def __init__(self,n,groups,attention=False,risk_pc=False):
        super().__init__();self.n=n;self.groups=groups;self.attention=attention;self.risk_pc=risk_pc
        assert sorted(j for g in groups for j in g)==list(range(n)) and len(groups)==4
        self.context=nn.Sequential(nn.Linear(n+3,12),nn.Tanh(),nn.Linear(12,8),nn.Tanh())
        self.prior=nn.Linear(8,3)
        nn.init.zeros_(self.prior.weight);nn.init.zeros_(self.prior.bias)
        self.decoder=nn.Sequential(nn.Linear(7,8),nn.Tanh(),nn.Linear(8,3))
        with torch.no_grad():
            self.decoder[-1].weight[:,4:].zero_()
        self.attn=nn.Sequential(nn.Linear(11,8),nn.Tanh(),nn.Linear(8,3)) if attention else None
        if self.attn:
            nn.init.zeros_(self.attn[-1].weight);nn.init.zeros_(self.attn[-1].bias)
        self.risk_context=nn.Sequential(nn.Linear(3,8),nn.Tanh(),nn.Linear(8,6),nn.Tanh()) if risk_pc else None
        self.risk_head=nn.Linear(6,3) if risk_pc else None
        if self.risk_head:
            nn.init.zeros_(self.risk_head.weight);nn.init.zeros_(self.risk_head.bias)
        self.register_buffer('base_weights',torch.tensor(BASE_WEIGHTS,dtype=torch.float32))

    def observations(self,x):
        return torch.stack([x[:,g].mean(1) for g in self.groups],1)

    def disagreement(self,components,parent):
        return torch.clamp(torch.log(components/parent[:,None]),-RISK_LOG_CLIP,RISK_LOG_CLIP)

    def precision(self,x,d):
        if self.attn is None:return x.new_ones((len(x),3))
        q=self.observations(x)
        v=torch.stack([(x[:,g]**2).mean(1) for g in self.groups],1)
        return .5+1.5*torch.softmax(self.attn(torch.cat([q,v,d],1)),1)

    def weights(self,state):
        u=.04*torch.tanh(state);u=u-u.mean(1,keepdim=True)
        return self.base_weights.to(state.dtype)[None]+u

    def disagreement_energy(self,q,d,s,s0,w):
        pred=self.decoder(torch.cat([q,s],1))
        return .5*(w*(d-pred)**2).mean(1)+.25*((s-s0)**2).mean(1)

    def predicted_risk(self,d):
        if self.risk_head is None:raise RuntimeError('Target-risk head disabled')
        h=self.risk_context(d)
        return torch.sigmoid(self.risk_head(h))

    def risk_energy(self,s,s0,risk):
        expected=(self.weights(s)*risk).sum(1)
        return expected+.25*((s-s0)**2).mean(1)

    def forward(self,x,components,parent,steps=3):
        if not 0<=steps<=8:raise ValueError('Inference budget exceeded')
        q=self.observations(x);d=self.disagreement(components,parent)
        h=self.context(torch.cat([x,d],1));s0=self.prior(h);s=s0
        w=self.precision(x,d);risk=self.predicted_risk(d) if self.risk_pc else None
        def energy(z):
            return self.risk_energy(z,s0,risk) if self.risk_pc else self.disagreement_energy(q,d,z,s0,w)
        with torch.enable_grad():
            if not s.requires_grad:s=s.detach().requires_grad_(True)
            e=energy(s);path=[e]
            for _ in range(steps):
                g=torch.autograd.grad(e.sum(),s,create_graph=self.training,retain_graph=True)[0]
                best=s;eb=e
                for lr in (.5,.25,.125):
                    t=s-lr*g;et=energy(t);take=(et<eb)[:,None]
                    best=torch.where(take,t,best);eb=torch.minimum(eb,et)
                s=best;e=energy(s);path.append(e)
        mix=(self.weights(s)*components).sum(1)
        raw=torch.log(torch.clamp(mix/parent,min=1e-6))
        r=.04*torch.tanh(raw/.04)
        out={'energy':torch.stack(path,1),'precision':w,'state':s,'initial':s0,'weights':self.weights(s),'disagreement':d}
        if risk is not None:out['risk']=risk
        return r,out

    def routing_loss(self,x,components,parent,y):
        d=self.disagreement(components,parent);h=self.context(torch.cat([x,d],1));logits=self.prior(h)
        target=torch.argmin(torch.abs(components-y[:,None]),dim=1)
        return torch.nn.functional.cross_entropy(logits,target)

    def risk_loss(self,components,parent,y):
        d=self.disagreement(components,parent);pred=self.predicted_risk(d)
        target=torch.clamp(torch.abs(torch.log(y[:,None]/components))/RISK_LOG_CLIP,0,1)
        return torch.nn.functional.smooth_l1_loss(pred,target)


def evaluate(m,state,x,parent,components,steps=None):
    c,p=_validate_components(components,parent)
    tx=np.clip((x-np.array(state['mean']))/np.array(state['scale']),-8,8)
    m.eval();tp=torch.tensor(p,dtype=torch.float32);tc=torch.tensor(c,dtype=torch.float32)
    r,a=m(torch.tensor(tx,dtype=torch.float32),tc,tp,steps=state['config']['steps'] if steps is None else steps)
    pred=p*np.exp(r.detach().numpy().astype(float))
    keys=('energy','precision','weights','disagreement','risk')
    return pred,{k:v.detach().numpy() for k,v in a.items() if k in keys}


def fit(x,y,parent,components,groups,config,seed,epochs=None,stop=None):
    torch.set_num_threads(1);torch.manual_seed(seed)
    components,parent=_validate_components(components,parent)
    mean=x.mean(0);scale=np.maximum(x.std(0),1e-6)
    risk_pc=bool(config.get('risk_pc',False))
    state={'mean':mean.tolist(),'scale':scale.tolist(),'groups':groups,'config':config,'n':x.shape[1],'seed':seed,'family':'w07_component_target_risk_pc_g03' if risk_pc else 'w07_component_mixer_pc_g01'}
    m=ConditionalMixerPC(x.shape[1],groups,config.get('attention',False),risk_pc=risk_pc)
    tx=torch.tensor(np.clip((x-mean)/scale,-8,8),dtype=torch.float32)
    yp=torch.tensor(y,dtype=torch.float32);pp=torch.tensor(parent,dtype=torch.float32);cc=torch.tensor(components,dtype=torch.float32)
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01)
    rng=np.random.default_rng(seed);curve=[];best=float('inf');chosen=0;last=0

    def measure(ep):
        pred,a=evaluate(m,state,x,parent,components)
        row={'epoch':ep,'train_wmape':float(abs(pred-y).sum()/abs(y).sum()),'energy_start':float(a['energy'][:,0].mean()),'energy_end':float(a['energy'][:,-1].mean()),'weight_mean':a['weights'].mean(0).tolist()}
        if 'risk' in a:row['risk_mean']=a['risk'].mean(0).tolist()
        if stop is not None:
            sx,sy,sp,sc=stop;p,b=evaluate(m,state,sx,sp,sc)
            row.update(stop_wmape=float(abs(p-sy).sum()/abs(sy).sum()),stop_weight_mean=b['weights'].mean(0).tolist())
            if 'risk' in b:row['stop_risk_mean']=b['risk'].mean(0).tolist()
        curve.append(row);return row

    first=measure(0)
    if stop is not None:
        best=min(first['stop_wmape'],float(abs(stop[1]-stop[2]).sum()/abs(stop[1]).sum()))
    total=60 if epochs is None else epochs
    for ep in range(1,total+1):
        m.train()
        for ids in np.array_split(rng.permutation(len(x)),max(1,int(np.ceil(len(x)/256)))):
            r,a=m(tx[ids],cc[ids],pp[ids],config['steps']);pred=pp[ids]*torch.exp(r)
            loss=(pred-yp[ids]).abs().mean()/float(np.mean(y))
            if config.get('aux',0)>0:loss=loss+config['aux']*m.routing_loss(tx[ids],cc[ids],pp[ids],yp[ids])
            if risk_pc and config.get('risk_aux',0)>0:loss=loss+config['risk_aux']*m.risk_loss(cc[ids],pp[ids],yp[ids])
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5);opt.step()
        if ep%5==0 or ep==total:
            row=measure(ep)
            if stop is not None and row['stop_wmape']<best-1e-7:best=row['stop_wmape'];chosen=ep;last=ep
            if stop is not None and ep>=20 and ep-last>=20:break
    state.update(curve=curve,selected_epochs=chosen if stop is not None else total,parameters=sum(p.numel() for p in m.parameters()))
    return m,state


def load(path):
    z=torch.load(path,map_location='cpu',weights_only=True);s=z['state'];c=s['config']
    m=ConditionalMixerPC(s['n'],s['groups'],c.get('attention',False),risk_pc=bool(c.get('risk_pc',False)));m.load_state_dict(z['weights']);m.eval();return m,s
