"""Extend an actual fit-local expert function with new channel coupling.

This changes the function inside W07 rather than learning another OOF residual
regressor. The initial expert was trained only on the current fit subset. New
zero-output coupling preserves its exact initial function; its coefficient is
the existing W07 membership coefficient, never fitted to official receipts.
Train the expert's physical LAD objective; choose epochs by the resulting W07
composition on internal selection. The query is never part of the warm fit.
"""
from pathlib import Path
import hashlib, importlib.util, copy
import joblib
import numpy as np
import torch
from torch import nn


def physical_training_loss(expert, original_expert, parent, truth, coefficient, scale, objective):
    """Match the deployed composition instead of an isolated component."""
    if objective=='expert_lad':
        prediction=expert
    elif objective=='composition_lad':
        prediction=parent+coefficient*(expert-original_expert)
    else:
        raise ValueError('Unknown physical training objective')
    return torch.abs(prediction-truth).mean()/scale


def robust_optimizer_step(module,optimizer,closure,method='adamw',radius=.02):
    """Two-pass local sharpness objective; restore perturbation before updating."""
    if method not in ('adamw','sharpness_aware'):raise ValueError('Unknown optimizer mechanism')
    optimizer.zero_grad();loss=closure();loss.backward()
    if method=='sharpness_aware':
        params=[p for p in module.parameters() if p.grad is not None]
        norm=torch.sqrt(sum(p.grad.detach().square().sum() for p in params))
        changes=[radius*p.grad.detach().clone()/(norm+1e-12) for p in params]
        with torch.no_grad():
            for p,e in zip(params,changes):p.add_(e)
        try:
            optimizer.zero_grad();worst=closure();worst.backward()
        finally:
            with torch.no_grad():
                for p,e in zip(params,changes):p.sub_(e)
    nn.utils.clip_grad_norm_(module.parameters(),2.);optimizer.step()
    return float(loss.detach())


class ChannelCoupling(nn.Module):
    def __init__(self,channels,width,mode):
        super().__init__();self.mode=mode
        if mode=='bilinear':
            self.projection=nn.Parameter(torch.randn(channels,width,4)*.02)
            self.head=nn.Linear(4,1)
        else:
            self.identity=nn.Parameter(torch.randn(channels,width)*.01)
            self.attention=nn.MultiheadAttention(width,2,batch_first=True,dropout=0.)
            self.head=nn.Linear(width,1)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)

    def forward(self,state):
        if self.mode=='bilinear':
            u=torch.einsum('bcw,cwr->bcr',state,self.projection)
            features=(u.sum(1).square()-u.square().sum(1))/(2*np.sqrt(state.shape[1]))
        else:
            z=state+self.identity
            mixed,_=self.attention(z,z,z,need_weights=True)
            features=(z+mixed).mean(1)
        return self.head(features).squeeze(1)


class WarmChannelCoupling:
    def __init__(self,config,names,seed):
        self.config=dict(config);self.names=list(names);self.seed=int(seed);self.epochs=0

    def construct(self):
        source=Path(self.config['warm_source_path'])
        if hashlib.sha256(source.read_bytes()).hexdigest()!=self.config['warm_source_sha256']:raise ValueError('Warm source changed')
        spec=importlib.util.spec_from_file_location('_warm_channel_original',source)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        c=self.checkpoint;p=module.validate_recipe(c['recipe'])
        if p['backbone']!='additive' or p['mode']!='median_mae' or c['cols']!=[1]:raise ValueError('Expected actual additive Time expert')
        self.columns=[self.names.index(n) for n in p['input_features']]
        self.original=module._model(len(self.columns),np.ones((2,2)),c['cols'],p,c['seed'])
        self.original.load_state_dict({k:torch.tensor(v) for k,v in c['state_dict'].items()})
        self.original.eval()
        for parameter in self.original.parameters():parameter.requires_grad_(False)
        channels=len(self.columns)+len(p['pair_names'] or [])+len(getattr(self,'extra_columns',[]))
        torch.manual_seed(self.seed);self.coupling=ChannelCoupling(channels,p['width'],self.config['coupling'])

    def initialize(self,x,y):
        torch.set_num_threads(1)
        path=Path(self.config['warm_checkpoint_path'])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=self.config['warm_checkpoint_sha256']:raise ValueError('Warm weights changed')
        checkpoint=torch.load(path,map_location='cpu',weights_only=True)
        self.checkpoint={**checkpoint,'state_dict':{k:v.detach().numpy() for k,v in checkpoint['state_dict'].items()}}
        if self.config.get('bridge_missing_fields',False):
            self.extra_columns=[i for i,n in enumerate(self.names) if n not in checkpoint['recipe']['input_features']]
            if not self.extra_columns:raise ValueError('No missing official fields to bridge')
            extra=np.asarray(x[:,self.extra_columns],float)
            self.extra_center=extra.mean(0);self.extra_scale=np.maximum(extra.std(0),1e-6)
        self.loss_scale=float(y[:,1].mean());self.lower=float(y[:,1].min()*.25);self.upper=float(y[:,1].max()*4)
        self.construct();return self.original_state(x)

    def original_state(self,x):
        c=self.checkpoint;tx=torch.tensor((x[:,self.columns]-np.asarray(c['center']))/np.asarray(c['scale']),dtype=torch.float32)
        with torch.no_grad():
            state=self.original.backbone(tx)
            log_value=(self.original.log_center+self.original.median_head(state)).squeeze(1)
            if getattr(self,'extra_columns',[]):
                extra=np.clip((x[:,self.extra_columns]-self.extra_center)/self.extra_scale,-6,6)
                width=state.shape[-1];frequencies=np.arange(1,width//2+1,dtype=float)/2
                angles=extra[:,:,None]*frequencies[None,None,:]
                bridge=np.concatenate([np.sin(angles),np.cos(angles)],axis=2)
                if bridge.shape[2]!=width:raise ValueError('Even channel width required')
                state=torch.cat([state,torch.tensor(bridge,dtype=state.dtype)],dim=1)
        return state,log_value

    def energy(self,state,target,anchor):
        return .5*(state-anchor).square().sum((1,2))+.5*(target-self.coupling(state)).square()+.05*target.square()

    def infer(self,anchor,steps=3,training=False,diagnostics=False):
        with torch.enable_grad():
            anchor=anchor.detach().requires_grad_(True);state=anchor;target=anchor.new_zeros(len(anchor),requires_grad=True);trace=[]
            for k in range(steps+1):
                energy=self.energy(state,target,anchor)
                if diagnostics:trace.append({'step':k,'energy':float(energy.detach().mean()),
                    'latent_movement':float((state-anchor).detach().square().mean().sqrt()),'target_movement':float(target.detach().square().mean().sqrt())})
                if k==steps:break
                ds,dt=torch.autograd.grad(energy.sum(),(state,target),create_graph=training)
                state=state-.1*ds;target=target-.4*dt
                if not training:state=state.detach().requires_grad_(True);target=target.detach().requires_grad_(True)
            return (target if training else target.detach()),trace

    def delta(self,x,steps=None,diagnostics=False):
        state,log_value=self.original_state(x);self.coupling.eval()
        if self.config['readout']=='joint_pc' or steps is not None:
            change,trace=self.infer(state,3 if steps is None else steps,diagnostics=diagnostics)
        else:
            with torch.no_grad():change=self.coupling(state)
            trace=[]
        difference=(torch.exp(torch.clamp(log_value+change,-25,25))-torch.exp(torch.clamp(log_value,-25,25))).detach().numpy()
        return difference,trace

    def predict_with_steps(self,x,parent,steps=None,diagnostics=False):
        if not self.epochs or steps==0:
            out=np.asarray(parent,float).copy();return (out,[]) if diagnostics else out
        difference,trace=self.delta(x,steps,diagnostics);out=np.asarray(parent,float).copy()
        out[:,1]=np.clip(parent[:,1]+self.config['member_coefficient']*difference,self.lower,self.upper)
        return (out,trace) if diagnostics else out

    def predict(self,x,parent):return self.predict_with_steps(x,parent)

    def save(self,path):
        state={k:v for k,v in self.__dict__.items() if k not in ('original','coupling')}
        weights={k:v.detach().numpy() for k,v in self.coupling.state_dict().items()} if hasattr(self,'coupling') else None
        joblib.dump({'schema':'warm_channel_coupling_v1','state':state,'weights':weights},path)

    @classmethod
    def load(cls,path):
        data=joblib.load(path)
        if data['schema']!='warm_channel_coupling_v1':raise ValueError('Wrong warm extension')
        model=cls.__new__(cls);model.__dict__.update(data['state'])
        if data['weights'] is not None:
            model.construct();model.coupling.load_state_dict({k:torch.tensor(v) for k,v in data['weights'].items()})
        return model


def fit_predict(config,x,y,parent,qx,qparent,names,seed,selection_y=None,selected_settings=None,callback=lambda:None):
    if selected_settings is not None and selection_y is not None:raise ValueError('Outer labels forbidden')
    if selected_settings is None and selection_y is None:raise ValueError('Internal selection required')
    fixed=dict(selected_settings) if selected_settings is not None else {'epochs':0,'coupling':config['coupling'],'readout':config['readout']}
    if (fixed['coupling'],fixed['readout'])!=(config['coupling'],config['readout']):raise ValueError('Frozen extension differs')
    maximum=fixed['epochs'] if selected_settings is not None else config.get('max_epochs',120)
    objective=config.get('training_objective','expert_lad')
    if objective not in ('expert_lad','composition_lad'):raise ValueError('Unknown training objective')
    model=WarmChannelCoupling(config,names,seed);curves=[]
    if maximum:
        callback();state,log_value=model.initialize(x,y);truth=torch.tensor(y[:,1],dtype=torch.float32)
        composition_parent=torch.tensor(parent[:,1],dtype=torch.float32)
        original_expert=torch.exp(torch.clamp(log_value,-25,25)).detach()
        optimizer=torch.optim.AdamW(model.coupling.parameters(),lr=.001,weight_decay=.01)
        random=np.random.default_rng(seed);best=float(abs(qparent[:,1]-selection_y[:,1]).mean()) if selection_y is not None else None;best_state=None
        for epoch in range(1,maximum+1):
            callback();model.coupling.train();losses=[]
            for batch in np.array_split(random.permutation(len(x)),max(1,int(np.ceil(len(x)/256)))):
                def closure():
                    if config['readout']=='joint_pc':change,_=model.infer(state[batch],training=True)
                    else:change=model.coupling(state[batch])
                    predicted=torch.exp(torch.clamp(log_value[batch]+change,-25,25))
                    return physical_training_loss(predicted,original_expert[batch],composition_parent[batch],truth[batch],
                        config['member_coefficient'],model.loss_scale,objective)
                losses.append(robust_optimizer_step(model.coupling,optimizer,closure,config.get('optimizer_mechanism','adamw')))
            model.epochs=epoch
            if epoch%10==0 or epoch==maximum:
                p=model.predict(qx,qparent);tp=model.predict(x,parent)
                row={'epoch':epoch,
                     'optimizer_mechanism':config.get('optimizer_mechanism','adamw'),
                     'training_loss_target':objective,'training_loss_physical_mae':float(np.mean(losses))*model.loss_scale,
                     'train_composition_oof_parent_mae':float(abs(tp[:,1]-y[:,1]).mean()),
                     'warm_fit_scope':'current supplied fit subset only; no query','original_expert_parameters_frozen':True}
                if objective=='expert_lad':row['training_expert_physical_mae']=row['training_loss_physical_mae']
                if selection_y is not None:
                    value=float(abs(p[:,1]-selection_y[:,1]).mean());row['internal_selection_composition_time_mae']=value
                    if value<best:best=value;fixed['epochs']=epoch;best_state=copy.deepcopy(model.coupling.state_dict())
                curves.append(row)
        model.epochs=fixed['epochs']
        if selection_y is not None and best_state is not None:model.coupling.load_state_dict(best_state)
    return {'model':model,'prediction':model.predict(qx,qparent),'train_prediction':model.predict(x,parent),
            'selected_settings':fixed,'selected_iterations':fixed['epochs'],'curves':curves}
