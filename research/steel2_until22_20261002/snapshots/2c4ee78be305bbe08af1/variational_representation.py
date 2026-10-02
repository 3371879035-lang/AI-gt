"""From-scratch supervised stochastic compression, with joint-state PC.

Architecture idea: Alemi et al. Deep Variational Information Bottleneck.
Custom physical-L1 regression and optional reciprocal PC; not paper replication.
No teacher, retrieval labels, pretraining, parent correction, or external weights.
"""
import copy
import numpy as np
import torch
from torch import nn
from model_common import Preprocessor, TabularModel, threads
from partition_attention import TokenBlock

DEFAULTS=dict(backbone='mlp', stochastic=True, beta=.01, use_pc=False,
    latent=8, width=128, attention_width=32, n_bins=4, pc_steps=3, pc_lr=.2,
    energy_weight=.01, lr=.001, weight_decay=.0001, batch_size=128,
    max_epochs=180, patience=25, target_mode='direct')


def gaussian_kl(mu, logvar):
    return .5*(mu.square()+logvar.exp()-1-logvar).mean(1)


class CompressionNet(nn.Module):
    def __init__(self, din, c):
        super().__init__(); self.c=c; d=int(c['latent']); w=int(c['width'])
        if c['backbone']=='mlp':
            self.body=nn.Sequential(nn.Linear(din,w),nn.SiLU(),nn.Linear(w,w),nn.SiLU())
            out=w
        elif c['backbone']=='attention':
            aw=int(c['attention_width']); g=int(c['n_bins'])+1; self.g=g
            self.maps=nn.ModuleList([nn.Linear(g,aw) for _ in range(21)])
            self.cat=nn.Linear(din-21*g,aw)
            self.ids=nn.Parameter(torch.randn(1,23,aw)*.02)
            self.cls=nn.Parameter(torch.zeros(1,1,aw))
            self.blocks=nn.ModuleList([TokenBlock(aw,2) for _ in range(2)])
            self.norm=nn.LayerNorm(aw); out=aw
        else: raise ValueError('Unknown representation')
        self.posterior=nn.Linear(out,2*d)
        self.head=nn.Sequential(nn.Linear(d,48),nn.Tanh(),nn.Linear(48,2))
        self.inverse=nn.Sequential(nn.Linear(2,32),nn.Tanh(),nn.Linear(32,d))
        with torch.no_grad():
            self.posterior.bias[d:]=-2

    def encode(self,x):
        if self.c['backbone']=='mlp': h=self.body(x)
        else:
            g=self.g
            t=torch.stack([m(x[:,i*g:(i+1)*g]) for i,m in enumerate(self.maps)]+
                          [self.cat(x[:,21*g:])],1)
            t=torch.cat([self.cls.expand(len(x),-1,-1),t],1)+self.ids
            for block in self.blocks:t=block(t)
            h=self.norm(t[:,0])
        mu,logvar=self.posterior(h).chunk(2,1)
        return mu,logvar.clamp(-6,2)

    def energy(self,z,t,anchor,logvar):
        # Both state variables are independent, even though initialized by head.
        return .5*((z-anchor).square()/(1+logvar.exp())).mean(1)+\
            .5*(t-self.head(z)).square().mean(1)+.1*(z-self.inverse(t)).square().mean(1)

    def infer(self,anchor,logvar,steps,training_graph):
        z=anchor; t=self.head(z); initial=t
        if not training_graph:
            anchor=anchor.detach();logvar=logvar.detach()
            z=z.detach().requires_grad_(True);t=t.detach().requires_grad_(True)
        else:
            # Initialization dependencies remain differentiable for outer loss,
            # but E's partial derivatives use independent local state arguments.
            z=z+torch.zeros_like(z,requires_grad=True)
            t=t+torch.zeros_like(t,requires_grad=True)
        energies=[self.energy(z,t,anchor,logvar)];zm=[];tm=[]
        for _ in range(steps):
            # Explicit partial Jacobian through independent arguments prevents
            # t=head(z) initialization from contaminating partial dE/dz.
            zz=z.clone();tt=t.clone()
            e=self.energy(zz,tt,anchor,logvar)
            gz,gt=torch.autograd.grad(e.sum(),(zz,tt),create_graph=training_graph)
            rate=float(self.c['pc_lr']);nz=z;nt=t
            for _ in range(10):
                cz=z-rate*gz;ct=t-rate*gt
                good=(self.energy(cz,ct,anchor,logvar).detach()<=energies[-1].detach()+1e-7)
                nz=torch.where(good[:,None],cz,nz);nt=torch.where(good[:,None],ct,nt)
                if bool(good.all()):break
                rate*=.5
            zm.append((nz-z).square().mean(1));tm.append((nt-t).square().mean(1))
            z,t=nz,nt;energies.append(self.energy(z,t,anchor,logvar))
        return t,dict(initial=initial,energy=energies,latent_motion=zm,target_motion=tm)

    def forward(self,x,steps=None,training_graph=False):
        mu,lv=self.encode(x)
        k=int(self.c['pc_steps'] if steps is None else steps) if self.c['use_pc'] else 0
        t,trace=self.infer(mu,lv,k,training_graph)
        return t[:,None,:],trace

    def fit_loss(self,x,truth,weight):
        mu,lv=self.encode(x);kl=gaussian_kl(mu,lv)
        anchors=[mu]
        if self.c['stochastic']:
            eps=torch.randn_like(mu);noise=(.5*lv).exp()*eps
            anchors=[mu+noise,mu-noise]  # Antithetic fit samples, no query noise.
        risks=[];energy=[]
        for a in anchors:
            k=int(self.c['pc_steps']) if self.c['use_pc'] else 0
            t,trace=self.infer(a,lv,k,True)
            risks.append(((t-truth).abs()*weight).mean())
            energy.append(trace['energy'][-1].mean())
        risk=torch.stack(risks).mean()
        # Reciprocal label-clamped term learns from current FIT labels only.
        clamped=self.energy(mu,truth,mu,lv).mean()
        compression=float(self.c['beta'])*kl.mean() if self.c['stochastic'] else kl.mean()*0
        loss=risk+compression+float(self.c['energy_weight'])*clamped
        return loss,dict(physical_normalized_L1=float(risk.detach()),
            KL_nats_per_dimension=float(kl.mean().detach()),
            posterior_variance=float(lv.exp().mean().detach()),
            label_clamped_fit_energy=float(clamped.detach()),
            free_state_energy=float(torch.stack(energy).mean().detach()))


class CompressionModel(TabularModel):
    network_class=CompressionNet
    def predict_with_steps(self,x,parent=None,steps=3,diagnostics=False):
        p,trace=self.normalized(x,steps=steps,diagnostics=diagnostics)
        p=p*self.ys+self.yc
        trajectory=[]
        if trace:
            trajectory=[float(torch.cat([t['energy'][i].detach() for t in trace]).mean())
                        for i in range(len(trace[0]['energy']))]
        return p,trajectory


def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    threads()
    if (selection_y is None)==(selected_settings is None):
        raise ValueError('Inner selection OR fixed refit only')
    if set(config)-set(DEFAULTS):raise ValueError('Unregistered config')
    c={**DEFAULTS,**config}
    if selected_settings is not None:
        c.update({k:selected_settings[k] for k in DEFAULTS if k in selected_settings})
    if c['target_mode']!='direct':raise ValueError('Independent origin only')
    epochs=int(c['max_epochs'] if selected_settings is None else selected_settings['epochs'])
    if not 1<=epochs<=350 or c['beta']<0 or not 1<=c['latent']<=32:
        raise ValueError('Invalid frozen budget')
    x=np.asarray(x,float);y=np.asarray(y,float)
    if y.shape!=(len(x),2) or len(x)<3 or not np.isfinite(y).all():raise ValueError('Bad fit labels')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all():raise ValueError('Bad inner labels')
    torch.manual_seed(int(seed));rng=np.random.default_rng(seed)
    prep=Preprocessor(x,names,c['n_bins']);yc=np.median(y,0);ys=np.maximum(y.std(0),1e-3)
    tx=torch.from_numpy(prep.transform(x));ty=torch.tensor((y-yc)/ys,dtype=torch.float32)
    weights=ys/np.maximum(np.abs(y).mean(0),1e-6);weights/=weights.mean()
    tw=torch.tensor(weights,dtype=torch.float32)
    net=CompressionNet(prep.output_dim,c);model=CompressionModel(net,c,prep,yc,ys)
    opt=torch.optim.AdamW(net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    curves=[];state=None;best=float('inf');best_epoch=0;stale=0
    for epoch in range(1,epochs+1):
        if callback:callback()
        net.train();order=rng.permutation(len(x));stats=[];losses=[]
        for start in range(0,len(x),c['batch_size']):
            ix=order[start:start+c['batch_size']];opt.zero_grad()
            loss,stat=net.fit_loss(tx[ix],ty[ix],tw)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite learning loss')
            loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step()
            stats.append(stat);losses.append(float(loss.detach()))
        row=dict(epoch=epoch,training_objective=float(np.mean(losses)),
                 **{k:float(np.mean([s[k] for s in stats])) for k in stats[0]})
        if selection_y is not None:
            pred=model.predict(query_x)
            valid=float((np.abs(pred-selection_y).sum(0)/np.abs(selection_y).sum(0)).mean())
            row['selection_wmape']=valid
            if valid<best-1e-7:
                best=valid;best_epoch=epoch;state=copy.deepcopy(net.state_dict());stale=0
            else:stale+=1
        curves.append(row)
        if selection_y is not None and stale>=c['patience']:break
    if state is not None:net.load_state_dict(state)
    settings={**c,'epochs':best_epoch if selection_y is not None else epochs,
        'current_fit_only':True,'parent_used':False,'target_order':['Iron','Time'],
        'deployment':'deterministic posterior-mean state readout, not exact predictive mixture median',
        'custom_VIB_regression_not_paper_reproduction':True}
    return dict(prediction=model.predict(query_x),train_prediction=model.predict(x),
                model=model,selected_settings=settings,curves=curves)
