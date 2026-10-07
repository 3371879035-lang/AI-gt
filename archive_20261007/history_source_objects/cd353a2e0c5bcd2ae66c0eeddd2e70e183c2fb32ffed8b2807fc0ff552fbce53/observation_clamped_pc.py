"""Observed-input errors constrain joint latent/Time predictive coding.

This custom regression mechanism borrows the input-error idea from Rao/Ballard
and Whittington/Bogacz, not their complete learning rule or paper implementation.
All weights, input statistics and target scales are learned on the current fit.
Fit input masking is an internal corruption, not extra data or sample chronology.
No labels, memory or updates to parameters are used at query inference.
"""
import copy
import numpy as np
import torch
from torch import nn
from model_common import Preprocessor, threads
from partition_attention import TokenBlock

TIME_FIELDS=('total_press_diff','upper_press_diff','lower_press_diff',
    'furnace_throat_temp','hot_air_temp','coal_rate','all_quality',
    'air_press_ratio','coke_rate')
DEFAULTS=dict(backbone='mlp',use_pc=True,latent=8,width=128,
    attention_width=32,pc_steps=3,pc_lr=.5,mask_probability=.25,
    reconstruction_weight=.05,energy_weight=.01,lr=.001,
    weight_decay=.0001,batch_size=128,max_epochs=180,patience=25)


class ObservationNet(nn.Module):
    def __init__(self,numeric_width,cat_width,c):
        super().__init__();self.c=c;self.n=numeric_width;self.cat_width=cat_width
        d=int(c['latent']);w=int(c['width'])
        if c['backbone']=='mlp':
            self.body=nn.Sequential(nn.Linear(2*self.n+cat_width,w),nn.SiLU(),
                nn.Linear(w,w),nn.SiLU());out=w
        elif c['backbone']=='attention':
            aw=int(c['attention_width'])
            self.maps=nn.ModuleList([nn.Linear(2,aw) for _ in range(self.n)])
            self.cat=nn.Linear(cat_width,aw)
            self.ids=nn.Parameter(torch.randn(1,self.n+2,aw)*.02)
            self.cls=nn.Parameter(torch.zeros(1,1,aw))
            self.blocks=nn.ModuleList([TokenBlock(aw,2) for _ in range(2)])
            self.norm=nn.LayerNorm(aw);out=aw
        else:raise ValueError('Unknown encoder')
        self.latent=nn.Linear(out,d)
        self.head=nn.Sequential(nn.Linear(d,48),nn.Tanh(),nn.Linear(48,1))
        self.measurement=nn.Sequential(nn.Linear(d,64),nn.SiLU(),nn.Linear(64,self.n))

    def encode(self,values,category,mask):
        observed=values*mask
        if self.c['backbone']=='mlp':h=self.body(torch.cat([observed,category,mask],1))
        else:
            tokens=torch.stack([m(torch.stack([observed[:,i],mask[:,i]],1))
                for i,m in enumerate(self.maps)]+[self.cat(category)],1)
            tokens=torch.cat([self.cls.expand(len(values),-1,-1),tokens],1)+self.ids
            for block in self.blocks:tokens=block(tokens)
            h=self.norm(tokens[:,0])
        return 2*torch.tanh(self.latent(h)/2)

    def energy(self,z,t,anchor,values,mask):
        # Missing fit-corrupted fields have no clamped observation in this term.
        error=(self.measurement(z)-values).square()*mask
        return .5*(z-anchor).square().mean(1)+\
            .5*error.sum(1)/mask.sum(1).clamp_min(1)+\
            .5*(t-self.head(z)).square().mean(1)

    def infer(self,anchor,values,mask,steps,training_graph):
        z=anchor;t=self.head(anchor);initial=t
        if not training_graph:
            anchor=anchor.detach();values=values.detach();mask=mask.detach()
            z=z.detach().requires_grad_(True);t=t.detach().requires_grad_(True)
        else:
            z=z+torch.zeros_like(z,requires_grad=True)
            t=t+torch.zeros_like(t,requires_grad=True)
        energies=[self.energy(z,t,anchor,values,mask)];zm=[];tm=[]
        for _ in range(int(steps)):
            # Partial state derivatives are independent local arguments, while
            # initialization remains differentiable to the outer training loss.
            zz=z.clone();tt=t.clone();e=self.energy(zz,tt,anchor,values,mask)
            gz,gt=torch.autograd.grad(e.sum(),(zz,tt),create_graph=training_graph)
            rate=float(self.c['pc_lr']);nz=z;nt=t
            accepted=torch.zeros(len(z),dtype=torch.bool,device=z.device)
            for _ in range(10):
                cz=z-rate*gz;ct=t-rate*gt
                good=(~accepted)&(self.energy(cz,ct,anchor,values,mask).detach()<=energies[-1].detach()+1e-7)
                nz=torch.where(good[:,None],cz,nz);nt=torch.where(good[:,None],ct,nt)
                accepted=accepted|good
                if bool(accepted.all()):break
                rate*=.5
            zm.append((nz-z).square().mean(1));tm.append((nt-t).square().mean(1))
            z,t=nz,nt;energies.append(self.energy(z,t,anchor,values,mask))
        return z,t,dict(initial=initial,energy=energies,latent_motion=zm,target_motion=tm)

    def forward(self,values,category,steps=None,training_graph=False,mask=None):
        mask=torch.ones_like(values) if mask is None else mask
        anchor=self.encode(values,category,mask)
        k=int(self.c['pc_steps'] if self.c['use_pc'] else 0) if steps is None else int(steps)
        z,t,trace=self.infer(anchor,values,mask,k,training_graph)
        return z,t,trace


class ObservationModel:
    def __init__(self,net,c,prep,numeric,center,scale,physical_scale):
        self.net=net;self.config=c;self.prep=prep;self.numeric=numeric
        self.center=center;self.scale=scale;self.physical_scale=physical_scale
    def inputs(self,x):
        tx=self.prep.transform(x)
        return torch.from_numpy(tx[:,self.numeric]),torch.from_numpy(tx[:,21:])
    def physical(self,t):return (self.center+self.scale*t.clamp(-8,8)).exp()
    def predict_with_steps(self,x,parent=None,steps=None,diagnostics=False):
        threads();self.net.eval();values,category=self.inputs(x);out=[];energy=[]
        if parent is None or np.asarray(parent).shape!=(len(values),2):raise ValueError('Matching Iron parent required')
        k=int(self.config['pc_steps'] if self.config['use_pc'] else 0) if steps is None else int(steps)
        if k not in (0,1,3):raise ValueError('Registered diagnostic inference steps only')
        with torch.enable_grad():
            for start in range(0,len(values),128):
                z,t,trace=self.net(values[start:start+128],category[start:start+128],steps=k)
                out.append(self.physical(t[:,0]).detach().numpy())
                if diagnostics:energy.append(torch.stack(trace['energy'],1).detach())
        time=np.concatenate(out) if out else np.empty(0,dtype='float32')
        pred=np.asarray(parent,float).copy();pred[:,1]=time
        trajectory=torch.cat(energy).mean(0).tolist() if energy else []
        return pred,trajectory
    def predict(self,x,parent=None):return self.predict_with_steps(x,parent)[0]
    def diagnostics(self,x):
        self.net.eval();values,category=self.inputs(x[:128])
        with torch.enable_grad():
            z,t,trace=self.net(values,category)
            return dict(observed_input_reconstruction_MSE=float((self.net.measurement(z)-values).square().mean().detach()),
                energy_trajectory=[float(e.mean().detach()) for e in trace['energy']],
                latent_motion=[float(v.mean().detach()) for v in trace['latent_motion']],
                target_motion=[float(v.mean().detach()) for v in trace['target_motion']],
                deployed_steps=self.config['pc_steps'] if self.config['use_pc'] else 0)
    def save(self,path):
        torch.save(dict(state=self.net.state_dict(),config=self.config,prep=self.prep.__dict__,
            numeric=self.numeric,center=self.center,scale=self.scale,physical_scale=self.physical_scale),path)
    @classmethod
    def load(cls,path):
        threads();v=torch.load(path,map_location='cpu',weights_only=False)
        prep=Preprocessor.__new__(Preprocessor);prep.__dict__.update(v['prep'])
        net=ObservationNet(len(v['numeric']),len(prep.levels)+1,v['config']);net.load_state_dict(v['state'])
        return cls(net,v['config'],prep,v['numeric'],v['center'],v['scale'],v['physical_scale'])


def fit_objective(model,values,category,truth,mask):
    z,t,trace=model.net(values,category,training_graph=True,mask=mask)
    risk=(model.physical(t[:,0])-truth).abs().mean()/model.physical_scale
    reconstruction=(model.net.measurement(z)-values).square().mean()
    energy=trace['energy'][-1].mean()
    loss=risk+model.config['reconstruction_weight']*reconstruction+model.config['energy_weight']*energy
    return loss,dict(physical_Time_L1=float(risk.detach()),
        fit_input_reconstruction_MSE=float(reconstruction.detach()),
        free_state_energy=float(energy.detach()),observed_fit_fraction=float(mask.mean().detach()))


def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    threads()
    if (selection_y is None)==(selected_settings is None):raise ValueError('Inner labels OR frozen refit')
    if set(config)-set(DEFAULTS):raise ValueError('Unregistered config')
    c={**DEFAULTS,**config}
    if selected_settings is not None:c.update({k:selected_settings[k] for k in DEFAULTS if k in selected_settings})
    epochs=int(c['max_epochs'] if selected_settings is None else selected_settings['epochs'])
    if not 0<=epochs<=250 or c['pc_steps']!=3 or not 0<c['pc_lr']<=1 or not 0<=c['mask_probability']<1:
        raise ValueError('Invalid finite learning/inference budget')
    if not 1<=c['latent']<=32 or c['attention_width']%2 or c['backbone'] not in ('mlp','attention'):
        raise ValueError('Invalid architecture')
    if min(c['reconstruction_weight'],c['energy_weight'])<0:raise ValueError('Negative risk weight')
    x,y,parent,query_x,query_parent=[np.asarray(v,float) for v in (x,y,parent,query_x,query_parent)]
    if len(x)<3 or x.shape!=(len(x),22) or y.shape!=(len(x),2) or parent.shape!=y.shape or query_parent.shape!=(len(query_x),2):
        raise ValueError('Wrong input/target/parent shape')
    if not all(np.isfinite(v).all() for v in (x,y,parent,query_x,query_parent)) or (y<=0).any():raise ValueError('Finite positive fit targets required')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=query_parent.shape or not np.isfinite(selection_y).all():raise ValueError('Bad inner labels')
    torch.manual_seed(seed);rng=np.random.default_rng(seed);prep=Preprocessor(x,names,0)
    numeric=[i for i,j in enumerate(prep.num_indices) if names[j] in TIME_FIELDS]
    if len(numeric)!=9:raise ValueError('Missing registered Time schema')
    logy=np.log(y[:,1]);center=float(np.median(logy));scale=max(float(logy.std()),1e-4)
    net=ObservationNet(len(numeric),len(prep.levels)+1,c)
    model=ObservationModel(net,c,prep,numeric,center,scale,max(float(y[:,1].std()),1e-3))
    values,category=model.inputs(x);truth=torch.tensor(y[:,1],dtype=torch.float32)
    opt=torch.optim.AdamW(net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    curves=[dict(epoch=0,fit_Time_MAE=float(abs(model.predict(x,parent)[:,1]-y[:,1]).mean()),
        observation_PC=model.diagnostics(x))]
    best=float('inf');state=None;best_epoch=0;stale=0
    if selection_y is not None:
        best=float(abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean())
        curves[0]['selection_Time_MAE']=best;state=copy.deepcopy(net.state_dict())
    for epoch in range(1,epochs+1):
        if callback:callback()
        net.train();order=rng.permutation(len(x));stats=[]
        for start in range(0,len(x),c['batch_size']):
            ix=order[start:start+c['batch_size']]
            mask=torch.from_numpy((rng.random((len(ix),len(numeric)))>=c['mask_probability']).astype('float32'))
            opt.zero_grad();loss,stat=fit_objective(model,values[ix],category[ix],truth[ix],mask)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite observation PC loss')
            loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step();stats.append(stat)
        row=dict(epoch=epoch,**{k:float(np.mean([s[k] for s in stats])) for k in stats[0]})
        if epoch==1 or epoch%10==0 or epoch==epochs:row['observation_PC']=model.diagnostics(x)
        if selection_y is not None:
            value=float(abs(model.predict(query_x,query_parent)[:,1]-selection_y[:,1]).mean());row['selection_Time_MAE']=value
            if value<best-1e-7:best=value;best_epoch=epoch;state=copy.deepcopy(net.state_dict());stale=0
            else:stale+=1
        curves.append(row)
        if selection_y is not None and stale>=c['patience']:break
    if state is not None:net.load_state_dict(state)
    curves[-1]['chosen_checkpoint_observation_PC']=model.diagnostics(x)
    settings={**c,'epochs':best_epoch if selection_y is not None else epochs,
        'current_fit_only':True,'parent_Time_used':False,'parent_Iron_unchanged':True,
        'fit_field_corruption_not_external_data':True,'query_inference_uses_observed_inputs_not_labels':True,
        'custom_observation_PC_not_complete_paper_learning_rule':True}
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),
        selected_settings=settings,curves=curves)
