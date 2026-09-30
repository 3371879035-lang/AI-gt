"""Bounded target-coupled conditional PC; gradients train parameters, not local Hebbian PC.
Inference has no target argument and updates only each query's latent state.
"""
import numpy as np
import torch
from torch import nn

class ConditionalPC(nn.Module):
    def __init__(self,n,groups,attention=False):
        super().__init__();self.n=n;self.groups=groups;self.attention=attention
        assert sorted(j for g in groups for j in g)==list(range(n)) and len(groups)==4
        self.enc=nn.Sequential(nn.Linear(n,12),nn.Tanh(),nn.Linear(12,4))
        self.prior=nn.Sequential(nn.Linear(n,12),nn.Tanh(),nn.Linear(12,1))
        nn.init.zeros_(self.prior[-1].weight);nn.init.zeros_(self.prior[-1].bias)
        self.decoder=nn.Linear(5,4)
        with torch.no_grad():self.decoder.weight[:,-1].zero_()
        self.attn=nn.Sequential(nn.Linear(8,6),nn.Tanh(),nn.Linear(6,4)) if attention else None
        if self.attn:
            nn.init.zeros_(self.attn[-1].weight);nn.init.zeros_(self.attn[-1].bias)
    def observations(self,x):return torch.stack([x[:,g].mean(1) for g in self.groups],1)
    def precision(self,x):
        if self.attn is None:return x.new_ones((len(x),4))
        q=self.observations(x);v=torch.stack([(x[:,g]**2).mean(1) for g in self.groups],1)
        return .5+2*torch.softmax(self.attn(torch.cat([q,v],1)),1)
    def energy(self,q,s,s0,w):
        return .5*(w*(q-self.decoder(s))**2).mean(1)+.25*((s-s0)**2).mean(1)
    def forward(self,x,parent,steps=3):
        if not 0<=steps<=8:raise ValueError('Inference budget exceeded')
        with torch.enable_grad():
            s0=torch.cat([self.enc(x),self.prior(x)],1);s=s0
            if not s.requires_grad:s=s.detach().requires_grad_(True)
            q=self.observations(x);w=self.precision(x);e=self.energy(q,s,s0,w);path=[e]
            for _ in range(steps):
                g=torch.autograd.grad(e.sum(),s,create_graph=self.training,retain_graph=True)[0]
                best=s;eb=e
                for lr in (.5,.25,.125):
                    t=s-lr*g;et=self.energy(q,t,s0,w);take=(et<eb)[:,None]
                    best=torch.where(take,t,best);eb=torch.minimum(eb,et)
                s=best;e=self.energy(q,s,s0,w);path.append(e)
            return .04*torch.tanh(s[:,-1]),{'energy':torch.stack(path,1),'precision':w,'state':s,'initial':s0}
    def clamped_loss(self,x,y,parent):
        # Clamped training residual is not provided to free inference.
        r=torch.atanh(torch.clamp(torch.log(y/parent)/.04,-.98,.98))
        state=torch.cat([self.enc(x),r[:,None]],1)
        # Fixed weight here: attention cannot hide clamped reconstruction error.
        return ((self.observations(x)-self.decoder(state))**2).mean()

def evaluate(m,state,x,parent,steps=None):
    tx=np.clip((x-np.array(state['mean']))/np.array(state['scale']),-8,8)
    m.eval();p=np.asarray(parent,dtype=float)
    r,a=m(torch.tensor(tx,dtype=torch.float32),torch.tensor(p,dtype=torch.float32),steps=state['config']['steps'] if steps is None else steps)
    return p*np.exp(r.detach().numpy().astype(float)),{k:v.detach().numpy() for k,v in a.items() if k in ('energy','precision')}

def fit(x,y,parent,groups,config,seed,epochs=None,stop=None):
    torch.set_num_threads(1);torch.manual_seed(seed)
    mean=x.mean(0);scale=np.maximum(x.std(0),1e-6)
    state={'mean':mean.tolist(),'scale':scale.tolist(),'groups':groups,'config':config,'n':x.shape[1],'seed':seed}
    m=ConditionalPC(x.shape[1],groups,config['attention'])
    tx=torch.tensor(np.clip((x-mean)/scale,-8,8),dtype=torch.float32)
    yp=torch.tensor(y,dtype=torch.float32);pp=torch.tensor(parent,dtype=torch.float32)
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01)
    rng=np.random.default_rng(seed);curve=[];best=float('inf');chosen=0;last=0
    def measure(ep):
        pred,a=evaluate(m,state,x,parent)
        row={'epoch':ep,'train_wmape':float(abs(pred-y).sum()/abs(y).sum()),'energy_start':float(a['energy'][:,0].mean()),'energy_end':float(a['energy'][:,-1].mean())}
        if stop is not None:
            sx,sy,sp=stop;p,b=evaluate(m,state,sx,sp)
            row['stop_wmape']=float(abs(p-sy).sum()/abs(sy).sum())
        curve.append(row);return row
    first=measure(0)
    if stop is not None:
        best=min(first['stop_wmape'],float(abs(stop[1]-stop[2]).sum()/abs(stop[1]).sum()))
    total=60 if epochs is None else epochs
    for ep in range(1,total+1):
        m.train()
        for ids in np.array_split(rng.permutation(len(x)),max(1,int(np.ceil(len(x)/256)))):
            r,a=m(tx[ids],pp[ids],config['steps']);pred=pp[ids]*torch.exp(r)
            loss=(pred-yp[ids]).abs().mean()/float(np.mean(y))
            if config['aux']>0:loss=loss+config['aux']*m.clamped_loss(tx[ids],yp[ids],pp[ids])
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
    m=ConditionalPC(s['n'],s['groups'],s['config']['attention']);m.load_state_dict(z['weights']);m.eval();return m,s
