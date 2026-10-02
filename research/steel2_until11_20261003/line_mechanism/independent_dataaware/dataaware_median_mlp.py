"""Architecture-inspired independent physical median-risk networks, not RealMLP reproduction.

TD-S's robust inputs/NTP/clock were actually trained before. This graph adds
feature-specific learned PBLD maps, trainable linear/Mish mixing, scheduled
dropout/AdamW decay and sequential fit-X unit-variance/he+5 initialization.
Exact control keeps the entire graph and changes only the initialization rule.
Iron and Time have independent networks, optimizers and internal checkpoints.
No parent predictions, support labels, external weights, or target ratios enter.
"""
import copy, math
import numpy as np
import torch
from torch import nn

DEFAULTS=dict(initialization='dataaware',width=256,layers=3,batch_size=256,
              max_epochs=256,schedule_horizon=256,base_lr=.2,
              dropout=.15,weight_decay=.02,trainable_activation=True)

def threads():torch.set_num_threads(1)

class FitPrep:
    def __init__(self,x,names):
        self.names=list(names)
        if len(names)!=22 or len(set(names))!=22 or 'spout_no' not in names:raise ValueError('Official 22 fields required')
        self.cat=names.index('spout_no');self.numeric=[i for i in range(22) if i!=self.cat]
        x=np.asarray(x,float);z=x[:,self.numeric];z=np.where(np.isfinite(z),z,np.nan)
        self.center=np.array([np.nanmedian(c) if np.isfinite(c).any() else 0. for c in z.T])
        z=np.where(np.isfinite(z),z,self.center)
        spread=np.quantile(z,.75,axis=0)-np.quantile(z,.25,axis=0)
        spread=np.where(spread>0,spread,.5*(z.max(0)-z.min(0)))
        self.factor=np.divide(1.,spread,out=np.zeros_like(spread),where=spread>0)
        self.levels=np.unique(x[np.isfinite(x[:,self.cat]),self.cat]).tolist()
        self.output_dim=21+len(self.levels)+1
    def transform(self,x):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=22:raise ValueError('X[N,22] required')
        z=x[:,self.numeric];z=np.where(np.isfinite(z),z,self.center);z=(z-self.center)*self.factor
        z=z/np.hypot(1.,z/3.)
        cat=np.zeros((len(x),len(self.levels)+1));lookup={v:i for i,v in enumerate(self.levels)}
        for i,v in enumerate(x[:,self.cat]):cat[i,lookup.get(v,len(self.levels))]=1.
        ans=np.c_[z,cat].astype('float32')
        if not np.isfinite(ans).all():raise FloatingPointError('Nonfinite preprocessing')
        return ans

class PBLD(nn.Module):
    def __init__(self,g):
        super().__init__()
        self.frequency=nn.Parameter(.1*torch.randn(21,16,generator=g))
        self.phase=nn.Parameter(math.pi*(2*torch.rand(21,16,generator=g)-1))
        self.weight=nn.Parameter((2*torch.rand(21,16,3,generator=g)-1)/4)
        self.bias=nn.Parameter((2*torch.rand(21,3,generator=g)-1)/4)
    def forward(self,x):
        z=x[:,:21];period=torch.cos(2*math.pi*z[:,:,None]*self.frequency+self.phase)
        learned=torch.einsum('bnk,nko->bno',period,self.weight)+self.bias
        return torch.cat((torch.cat((z[:,:,None],learned),2).reshape(len(x),84),x[:,21:]),1)

class NTP(nn.Module):
    def __init__(self,inp,out,g):
        super().__init__();self.inp=inp
        self.weight=nn.Parameter(torch.randn(inp,out,generator=g));self.bias=nn.Parameter(torch.randn(out,generator=g))
    def forward(self,x):return x@self.weight/math.sqrt(self.inp)+self.bias

class MedianNet(nn.Module):
    def __init__(self,d,c,seed):
        super().__init__();g=torch.Generator().manual_seed(int(seed));self.encoder=PBLD(g)
        self.input_dim=84+d-21;self.scale=nn.Parameter(torch.ones(self.input_dim))
        self.blocks=nn.ModuleList([NTP(self.input_dim if i==0 else c['width'],c['width'],g) for i in range(3)])
        self.alpha=nn.ParameterList([nn.Parameter(torch.ones(c['width']),requires_grad=c['trainable_activation']) for _ in range(3)])
        self.head=NTP(c['width'],1,g);self.dropout_probability=0.
    def mix(self,z,i):return z+self.alpha[i]*(nn.functional.mish(z)-z)
    def forward(self,x):
        x=self.encoder(x)*self.scale
        for i,b in enumerate(self.blocks):
            x=self.mix(b(x),i);x=nn.functional.dropout(x,self.dropout_probability,training=self.training)
        return self.head(x)[:,0]

def heplus_bias(u,g):
    # Five fit-row preactivations per neuron, weights from a uniform simplex.
    idx=torch.randint(len(u),(u.shape[1],5),generator=g)
    w=-torch.log(torch.rand((u.shape[1],5),generator=g).clamp_min(1e-8));w=w/w.sum(1,keepdim=True)
    selected=u[idx,torch.arange(u.shape[1])[:,None]]
    return -(selected*w).sum(1)

def initialize(net,tx,rule,seed):
    net.eval();g=torch.Generator().manual_seed(int(seed)+100003);trace=[]
    with torch.no_grad():
        h=net.encoder(tx)*net.scale
        for i,layer in enumerate(list(net.blocks)+[net.head]):
            u=h@layer.weight/math.sqrt(layer.inp);before=u.std(0,correction=0)
            if rule=='dataaware':
                denom=before.clamp_min(1e-4);layer.weight.div_(denom)
                u=h@layer.weight/math.sqrt(layer.inp);layer.bias.copy_(heplus_bias(u,g))
            elif rule!='neutral':raise ValueError('Unknown initialization')
            after=u.std(0,correction=0);h=u+layer.bias
            trace.append(dict(layer=i,preactivation_std_before_min=float(before.min()),preactivation_std_before_max=float(before.max()),
                 preactivation_std_after_min=float(after.min()),preactivation_std_after_max=float(after.max()),
                 degenerate_units_below_floor=int((before<1e-4).sum()),bias_abs_mean=float(layer.bias.abs().mean()),fit_rows=len(tx)))
            if i<3:h=net.mix(h,i)
        assert torch.isfinite(h).all()
    return trace

def parameter_groups(net):
    layers=list(net.blocks)+[net.head]
    return [dict(params=list(net.encoder.parameters()),role='numeric_embedding',lr_factor=.1,wd_factor=1.),
      dict(params=[net.scale],role='input_scale',lr_factor=6.,wd_factor=1.),
      dict(params=[l.weight for l in layers],role='ntp_weights',lr_factor=1.,wd_factor=1.),
      dict(params=[l.bias for l in layers],role='bias',lr_factor=.1,wd_factor=0.),
      dict(params=[p for p in net.alpha if p.requires_grad],role='activation',lr_factor=.1,wd_factor=1.)]

def schedules(epoch,batch,n_batches,c):
    # The refit's selected epoch never replaces the original training horizon.
    t=((epoch-1)*n_batches+batch)/(c['schedule_horizon']*n_batches)
    return .5-.5*math.cos(2*math.pi*math.log2(1+15*t)),.5*(1+math.cos(math.pi*(max(1.,2*t)-1)))

def physical_loss(z,center,scale,truth,mean_target):
    return (center+scale*z-truth).abs().mean()/mean_target

class IndependentModel:
    def __init__(self,c,prep,center,scale,ranges,nets,initialization_traces):
        self.config=c;self.prep=prep;self.center=center;self.scale=scale;self.ranges=ranges;self.nets=nets;self.initialization_traces=initialization_traces
    def predict(self,x,parent=None):
        threads();tx=torch.from_numpy(self.prep.transform(x));outputs=[]
        for j,net in enumerate(self.nets):
            net.eval()
            with torch.no_grad():a=torch.cat([net(tx[i:i+256]) for i in range(0,len(tx),256)]).numpy().astype(float) if len(tx) else np.empty(0)
            outputs.append(np.clip(self.center[j]+self.scale[j]*a,*self.ranges[j]))
        out=np.column_stack(outputs)
        if not np.isfinite(out).all() or (out<=0).any():raise FloatingPointError('Invalid physical predictions')
        return out
    def save(self,path):
        torch.save(dict(config=self.config,prep=self.prep.__dict__,center=self.center,scale=self.scale,ranges=self.ranges,
           states=[n.state_dict() for n in self.nets],initialization_traces=self.initialization_traces),path)
    @classmethod
    def load(cls,path):
        threads();s=torch.load(path,map_location='cpu',weights_only=False);p=FitPrep.__new__(FitPrep);p.__dict__.update(s['prep'])
        nets=[MedianNet(p.output_dim,s['config'],0) for _ in range(2)]
        for n,state in zip(nets,s['states']):n.load_state_dict(state)
        return cls(s['config'],p,s['center'],s['scale'],s['ranges'],nets,s['initialization_traces'])
    def diagnostics(self):
        return dict(parent_used=False,independent_target_networks=True,parameters_per_target=[sum(p.numel() for p in n.parameters()) for n in self.nets],
          actual_init_rule=self.config['initialization'],initialization=self.initialization_traces,
          numeric_embedding='learned 21x(1 direct + 3 cosine-linear)',activation='z + alpha*(Mish(z)-z)',
          selected_alpha_mean=[float(torch.cat([a.detach() for a in n.alpha]).mean()) for n in self.nets],
          selected_scale_min=[float(n.scale.detach().min()) for n in self.nets],selected_scale_max=[float(n.scale.detach().max()) for n in self.nets],
          target_ranges_from_current_fit=self.ranges.tolist())

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    threads()
    if (selection_y is None)==(selected_settings is None):raise ValueError('Inner selection OR frozen refit')
    if set(config)-set(DEFAULTS):raise ValueError('Unknown config')
    c={**DEFAULTS,**config}
    if c['initialization'] not in ('neutral','dataaware') or type(c['trainable_activation'])!=bool:raise ValueError('Invalid mechanism')
    for k in ('width','layers','batch_size','schedule_horizon','base_lr','dropout','weight_decay'):
        if c[k]!=DEFAULTS[k]:raise ValueError('No architecture/rate/seed sweep')
    if not 0<=int(c['max_epochs'])<=256 or c['max_epochs']!=int(c['max_epochs']):raise ValueError('Invalid budget')
    x,y,query_x=np.asarray(x,float),np.asarray(y,float),np.asarray(query_x,float)
    if x.shape!=(len(x),22) or len(x)<4 or y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any():raise ValueError('Invalid fit rows')
    if selected_settings is not None:
        if any(selected_settings[k]!=c[k] for k in DEFAULTS):raise ValueError('Frozen recipe changed')
        epochs=selected_settings['target_epochs']
        if len(epochs)!=2 or any(int(e)!=e or not 0<=e<=c['max_epochs'] for e in epochs):raise ValueError('Invalid target epochs')
    else:
        epochs=[int(c['max_epochs'])]*2;selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all() or (selection_y<=0).any():raise ValueError('Invalid internal selection targets')
    prep=FitPrep(x,names);tx=torch.from_numpy(prep.transform(x))
    center=np.median(y,axis=0);scale=np.maximum(y.std(0),1e-4);means=y.mean(0);ranges=np.array([y.min(0),y.max(0)]).T
    nets=[];traces=[];curves=[];chosen=[]
    for j in range(2):
        # Independent target initialization, stochastic masks and optimization.
        target_seed=int(seed)+j*1009;net=MedianNet(prep.output_dim,c,target_seed)
        init=initialize(net,tx,c['initialization'],target_seed);nets.append(net);traces.append(init)
        groups=parameter_groups(net);opt=torch.optim.AdamW(groups,betas=(.9,.95),eps=1e-8)
        rng=np.random.default_rng(target_seed);torch.manual_seed(target_seed+200003)
        truth=torch.tensor(y[:,j],dtype=torch.float32);best=float('inf');best_epoch=0;best_state=None;nb=math.ceil(len(x)/256)
        for epoch in range(int(epochs[j])+1):
            if callback:callback()
            losses=[];gn={g['role']:[] for g in groups};lr_values=[];drop_values=[]
            if epoch:
                net.train();order=rng.permutation(len(x))
                for batch,start in enumerate(range(0,len(x),256)):
                    lrclock,regularizer=schedules(epoch,batch,nb,c)
                    net.dropout_probability=c['dropout']*regularizer;lr_values.append(c['base_lr']*lrclock);drop_values.append(net.dropout_probability)
                    for g in opt.param_groups:g['lr']=c['base_lr']*lrclock*g['lr_factor'];g['weight_decay']=c['weight_decay']*regularizer*g['wd_factor']
                    ix=order[start:start+256];opt.zero_grad(set_to_none=True)
                    loss=physical_loss(net(tx[ix]),center[j],scale[j],truth[ix],means[j])
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training risk')
                    loss.backward()
                    for g in groups:gn[g['role']].append(float(sum(p.grad.detach().square().sum() for p in g['params'] if p.grad is not None).sqrt()) if g['params'] else 0.)
                    opt.step();losses.append(float(loss.detach()))
            net.eval()
            with torch.no_grad():raw=center[j]+scale[j]*net(tx).numpy().astype(float)
            row=dict(target=('Iron','Time')[j],epoch=epoch,fit_physical_MAE=float(abs(raw-y[:,j]).mean()),
                fit_physical_WMAPE=float(abs(raw-y[:,j]).sum()/y[:,j].sum()),schedule_horizon=256,
                alpha_mean=float(torch.cat([a.detach() for a in net.alpha]).mean()),scale_min=float(net.scale.detach().min()),scale_max=float(net.scale.detach().max()),query_labels_used_for_gradient=False)
            if losses:row.update(training_objective=float(np.mean(losses)),base_lr_first=lr_values[0],base_lr_last=lr_values[-1],dropout_first=drop_values[0],dropout_last=drop_values[-1],gradient_norm_by_group={k:float(np.mean(v)) for k,v in gn.items()})
            if selection_y is not None:
                q=torch.from_numpy(prep.transform(query_x))
                with torch.no_grad():pred=np.clip(center[j]+scale[j]*torch.cat([net(q[i:i+256]) for i in range(0,len(q),256)]).numpy().astype(float),*ranges[j])
                error=float(abs(pred-selection_y[:,j]).mean());row['inner_target_MAE']=error
                if error<best-1e-8:best=error;best_epoch=epoch;best_state=copy.deepcopy(net.state_dict())
            curves.append(row)
        if best_state is not None:net.load_state_dict(best_state)
        chosen.append(best_epoch if selection_y is not None else int(epochs[j]))
    model=IndependentModel(c,prep,center,scale,ranges,nets,traces)
    settings={**c,'target_epochs':chosen,'epochs':max(chosen),'target_order':['Iron','Time'],
      'target_specific_internal_selection':True,'full_RealMLP_reproduction':False,'physical_L1_not_MSE':True,'parent_used':False}
    return dict(model=model,prediction=model.predict(query_x),train_prediction=model.predict(x),selected_settings=settings,curves=curves,diagnostics=model.diagnostics())
