"""W07b-component conditional mixture with bounded predictive-coding refinement.

The frozen W07b-family proxy is represented by three calibrated components
(B, archived base7 mean, archived top16 mean). Zero logits reproduce the frozen
0.35/0.15/0.50 mixture exactly. Training may learn a row-conditional bounded
redistribution among those components. Free inference never receives labels and
updates only per-query mixture logits; model parameters are fixed.
"""
import numpy as np
import torch
from torch import nn

BASE_WEIGHTS = (0.35, 0.15, 0.50)


def _validate_components(c, parent):
    c=np.asarray(c,float);p=np.asarray(parent,float)
    if c.ndim!=2 or c.shape[1]!=3 or p.shape!=(len(c),):raise ValueError('Expected [n,3] components and [n] parent')
    if not np.isfinite(c).all() or not np.isfinite(p).all() or (c<=0).any() or (p<=0).any():raise ValueError('Bad mixture inputs')
    expected=c@np.asarray(BASE_WEIGHTS,float)
    if not np.allclose(expected,p,rtol=0,atol=2e-5):raise ValueError('Components do not reconstruct W07b parent')
    return c,p


class ConditionalMixerPC(nn.Module):
    def __init__(self,n,groups,attention=False):
        super().__init__();self.n=n;self.groups=groups;self.attention=attention
        assert sorted(j for g in groups for j in g)==list(range(n)) and len(groups)==4
        # A compact context encoder; the routing head is exactly zero at init.
        self.context=nn.Sequential(nn.Linear(n+3,12),nn.Tanh(),nn.Linear(12,8),nn.Tanh())
        self.prior=nn.Linear(8,3)
        nn.init.zeros_(self.prior.weight);nn.init.zeros_(self.prior.bias)
        # PC reconstructs the observable component-disagreement coordinates from
        # group summaries and the latent mixture logits.
        self.decoder=nn.Sequential(nn.Linear(7,8),nn.Tanh(),nn.Linear(8,3))
        with torch.no_grad():
            self.decoder[-1].weight[:,4:].zero_()
        self.attn=nn.Sequential(nn.Linear(11,8),nn.Tanh(),nn.Linear(8,3)) if attention else None
        if self.attn:
            nn.init.zeros_(self.attn[-1].weight);nn.init.zeros_(self.attn[-1].bias)
        self.register_buffer('base_weights',torch.tensor(BASE_WEIGHTS,dtype=torch.float32))

    def observations(self,x):
        return torch.stack([x[:,g].mean(1) for g in self.groups],1)

    def disagreement(self,components,parent):
        # Log-ratios are scale-free and fully observable at inference.
        return torch.clamp(torch.log(components/parent[:,None]),-.08,.08)

    def precision(self,x,d):
        if self.attn is None:return x.new_ones((len(x),3))
        q=self.observations(x)
        v=torch.stack([(x[:,g]**2).mean(1) for g in self.groups],1)
        # Sum of precisions is exactly three; each channel is in [0.5,2.0].
        return .5+1.5*torch.softmax(self.attn(torch.cat([q,v,d],1)),1)

    def weights(self,state):
        # Zero state -> exact W07b weights. Centering makes the perturbation sum
        # to zero; the 0.04 cap keeps all weights positive.
        u=.04*torch.tanh(state);u=u-u.mean(1,keepdim=True)
        return self.base_weights.to(state.dtype)[None]+u

    def energy(self,q,d,s,s0,w):
        pred=self.decoder(torch.cat([q,s],1))
        return .5*(w*(d-pred)**2).mean(1)+.25*((s-s0)**2).mean(1)

    def forward(self,x,components,parent,steps=3):
        if not 0<=steps<=8:raise ValueError('Inference budget exceeded')
        q=self.observations(x);d=self.disagreement(components,parent)
        h=self.context(torch.cat([x,d],1));s0=self.prior(h);s=s0
        w=self.precision(x,d)
        with torch.enable_grad():
            if not s.requires_grad:s=s.detach().requires_grad_(True)
            e=self.energy(q,d,s,s0,w);path=[e]
            for _ in range(steps):
                g=torch.autograd.grad(e.sum(),s,create_graph=self.training,retain_graph=True)[0]
                best=s;eb=e
                for lr in (.5,.25,.125):
                    t=s-lr*g;et=self.energy(q,d,t,s0,w);take=(et<eb)[:,None]
                    best=torch.where(take,t,best);eb=torch.minimum(eb,et)
                s=best;e=self.energy(q,d,s,s0,w);path.append(e)
        mix=(self.weights(s)*components).sum(1)
        # Bound the final correction while preserving the exact zero-state parent.
        raw=torch.log(torch.clamp(mix/parent,min=1e-6))
        r=.04*torch.tanh(raw/.04)
        return r,{'energy':torch.stack(path,1),'precision':w,'state':s,'initial':s0,'weights':self.weights(s),'disagreement':d}

    def routing_loss(self,x,components,parent,y):
        # Training-only supervision: learn which already-frozen W07b component is
        # locally least wrong. No target or oracle route is available at inference.
        d=self.disagreement(components,parent);h=self.context(torch.cat([x,d],1));logits=self.prior(h)
        target=torch.argmin(torch.abs(components-y[:,None]),dim=1)
        return torch.nn.functional.cross_entropy(logits,target)


def evaluate(m,state,x,parent,components,steps=None):
    c,p=_validate_components(components,parent)
    tx=np.clip((x-np.array(state['mean']))/np.array(state['scale']),-8,8)
    m.eval();tp=torch.tensor(p,dtype=torch.float32);tc=torch.tensor(c,dtype=torch.float32)
    r,a=m(torch.tensor(tx,dtype=torch.float32),tc,tp,steps=state['config']['steps'] if steps is None else steps)
    pred=p*np.exp(r.detach().numpy().astype(float))
    return pred,{k:v.detach().numpy() for k,v in a.items() if k in ('energy','precision','weights','disagreement')}


def fit(x,y,parent,components,groups,config,seed,epochs=None,stop=None):
    torch.set_num_threads(1);torch.manual_seed(seed)
    components,parent=_validate_components(components,parent)
    mean=x.mean(0);scale=np.maximum(x.std(0),1e-6)
    state={'mean':mean.tolist(),'scale':scale.tolist(),'groups':groups,'config':config,'n':x.shape[1],'seed':seed,'family':'w07_component_mixer_pc_g01'}
    m=ConditionalMixerPC(x.shape[1],groups,config['attention'])
    tx=torch.tensor(np.clip((x-mean)/scale,-8,8),dtype=torch.float32)
    yp=torch.tensor(y,dtype=torch.float32);pp=torch.tensor(parent,dtype=torch.float32);cc=torch.tensor(components,dtype=torch.float32)
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01)
    rng=np.random.default_rng(seed);curve=[];best=float('inf');chosen=0;last=0

    def measure(ep):
        pred,a=evaluate(m,state,x,parent,components)
        row={'epoch':ep,'train_wmape':float(abs(pred-y).sum()/abs(y).sum()),'energy_start':float(a['energy'][:,0].mean()),'energy_end':float(a['energy'][:,-1].mean()),'weight_mean':a['weights'].mean(0).tolist()}
        if stop is not None:
            sx,sy,sp,sc=stop;p,b=evaluate(m,state,sx,sp,sc)
            row.update(stop_wmape=float(abs(p-sy).sum()/abs(sy).sum()),stop_weight_mean=b['weights'].mean(0).tolist())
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
            if config['aux']>0:loss=loss+config['aux']*m.routing_loss(tx[ids],cc[ids],pp[ids],yp[ids])
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5);opt.step()
        if ep%5==0 or ep==total:
            row=measure(ep)
            if stop is not None and row['stop_wmape']<best-1e-7:best=row['stop_wmape'];chosen=ep;last=ep
            if stop is not None and ep>=20 and ep-last>=20:break
    state.update(curve=curve,selected_epochs=chosen if stop is not None else total,parameters=sum(p.numel() for p in m.parameters()))
    return m,state


def load(path):
    z=torch.load(path,map_location='cpu',weights_only=True);s=z['state']
    m=ConditionalMixerPC(s['n'],s['groups'],s['config']['attention']);m.load_state_dict(z['weights']);m.eval();return m,s
