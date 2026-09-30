"""Conditional target-error denoising, without query labels or online feedback.

This experimental inference mechanism learns to remove known Gaussian
perturbations of official training errors. Query error state starts at zero and
is updated with a frozen learned denoiser. This deterministic relaxation is not
claimed to sample the true conditional distribution or to return its median.
"""
import copy
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
import models

SIGMAS=(4.,2.,1.,.5)


def wmape(y,p,index):return float(np.abs(y[:,index]-p[:,index]).sum()/np.abs(y[:,index]).sum())


class ConditionalErrorDenoiser:
    def __init__(self,config,names,seed):
        self.config=dict(config);self.names=list(names);self.seed=int(seed)
        self.index=int(config.get('target_index',1));self.enabled=True
        if self.index not in (0,1):raise ValueError('Unknown target')

    def values(self,x,parent):
        x=np.asarray(x,float);p=np.asarray(parent,float)
        if x.ndim!=2 or x.shape[1]!=len(self.names) or p.shape!=(len(x),2):raise ValueError('Invalid input shape')
        if not np.isfinite(x).all() or not np.isfinite(p).all() or (p<=0).any():raise ValueError('Finite features and positive predicted parent required')
        return np.column_stack([x,np.log(p[:,0]),np.log(p[:,1]),np.log(p[:,0]/p[:,1])])

    def transform(self,x,parent):
        z=self.scaler.transform(self.values(x,parent)).astype(np.float32)
        if self.config.get('context_only',False):z[:,:len(self.names)]=0.
        return z

    def initialize(self,x,y,parent):
        if not np.isfinite(y).all() or (y<=0).any():raise ValueError('Positive fit labels required')
        residual=np.log(y[:,self.index]/parent[:,self.index])
        self.error_scale=max(float(residual.std()),1e-4)
        self.scaler=StandardScaler().fit(self.values(x,parent))
        torch.set_num_threads(1);torch.manual_seed(self.seed)
        self.body_family=self.config.get('body_family','predictive_coding')
        groups=copy.deepcopy(self.config.get('feature_groups'))
        if groups is not None:
            if not isinstance(groups,dict):groups={str(i):v for i,v in enumerate(groups)}
            groups.update(predicted_parent=list(range(len(self.names),len(self.names)+3)),
                          inferred_error_and_noise=[len(self.names)+3,len(self.names)+4])
        cfg={**self.config,'family':self.body_family,'feature_groups':groups,'raw_skip':False,
             'hidden':0,'group_attention':self.body_family=='group_attention_pc','zero_init_output':True}
        if self.body_family=='mlp':
            self.network=nn.Sequential(nn.Linear(len(self.names)+5,16),nn.SiLU(),nn.Linear(16,2))
            nn.init.zeros_(self.network[-1].weight);nn.init.zeros_(self.network[-1].bias)
        else:self.network=models.make_model(cfg,len(self.names)+5)
        return residual/self.error_scale

    def noise_prediction(self,z,state,sigma,latent_steps=None):
        if not isinstance(sigma,torch.Tensor):sigma=torch.full_like(state,float(sigma))
        inputs=torch.cat([z,state[:,None],sigma.log()[:,None]],dim=1)
        out=(self.network.forward_with_steps(inputs,int(latent_steps))
             if latent_steps is not None and self.body_family!='mlp' else self.network(inputs))
        return out[:,self.index]

    def predict_with_steps(self,x,parent,target_steps=None,latent_steps=None):
        steps=int(self.config.get('target_steps',4) if target_steps is None else target_steps)
        if steps not in (0,1,4):raise ValueError('Only declared zero/one/four target updates are allowed')
        out=np.asarray(parent,float).copy()
        if self.enabled and steps:
            z=torch.from_numpy(self.transform(x,parent));state=torch.zeros(len(x))
            self.network.eval()
            with torch.no_grad():
                for sigma in SIGMAS[:steps]:
                    predicted_noise=self.noise_prediction(z,state,sigma,latent_steps)
                    # Damped reconstruction of a latent error, with no query
                    # truth or batch statistics anywhere in the update.
                    state=state-.5*sigma*predicted_noise
                out[:,self.index]*=np.exp(state.numpy().astype(float)*self.error_scale)
        if not np.isfinite(out).all() or (out<=0).any():raise FloatingPointError('Invalid conditional denoising prediction')
        return out

    def predict(self,x,parent):return self.predict_with_steps(x,parent)

    def transform_manifest(self):
        return {'config':self.config,'enabled_by_internal_selection':self.enabled,'target_index':self.index,
            'error_scale_fit_only':self.error_scale,'noise_sigmas':list(SIGMAS),'update_damping':.5,
            'feature_mean':self.scaler.mean_.tolist(),'feature_scale':self.scaler.scale_.tolist(),
            'parameter_count':sum(p.numel() for p in self.network.parameters()),
            'fit_scope':'Official fit errors against independent OOF parents plus locally generated Gaussian perturbations',
            'query_scope':'Observed features, predicted parent and inferred error state; no query target or batch fitting',
            'training_objective':'Predict the known artificial Gaussian perturbation with squared error',
            'inference_limit':'Deterministic relaxation is not guaranteed to return a conditional median or unbiased samples'}


def fit_predict(config,x,y,parent,qx,qparent,names,seed,selection_y=None,selected_settings=None,callback=lambda:None):
    if config.get('family')!='conditional_denoising':raise ValueError('Unknown denoising family')
    refit=selected_settings is not None
    if not refit and selection_y is None:raise ValueError('Internal selection labels required')
    model=ConditionalErrorDenoiser(config,names,seed);error=model.initialize(x,y,parent)
    z=torch.from_numpy(model.transform(x,parent));error=torch.tensor(error,dtype=torch.float32)
    optimizer=torch.optim.AdamW(model.network.parameters(),lr=.001,weight_decay=.01)
    generator=torch.Generator().manual_seed(int(seed));sigma_values=torch.tensor(SIGMAS)
    best=None if refit else wmape(selection_y,qparent,model.index)
    chosen=0;stale=0;best_state=copy.deepcopy(model.network.state_dict())
    limit=int(selected_settings['epochs'] if refit else config.get('max_epochs',180));curves=[]
    batch=int(config.get('batch_size',128))
    if not refit:curves.append({'epoch':0,'selection_wmape':best,'candidate':'exact parent with zero target correction'})
    for epoch in range(1,limit+1):
        callback();model.network.train();order=torch.randperm(len(x),generator=generator);total=0.
        for start in range(0,len(x),batch):
            ix=order[start:start+batch]
            sigma=sigma_values[torch.randint(len(SIGMAS),(len(ix),),generator=generator)]
            noise=torch.randn(len(ix),generator=generator);state=error[ix]+sigma*noise
            optimizer.zero_grad();predicted_noise=model.noise_prediction(z[ix],state,sigma)
            loss=(predicted_noise-noise).square().mean()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite conditional denoising loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.network.parameters(),5.);optimizer.step()
            total+=float(loss.detach())*len(ix)
        if epoch%5==0 or epoch==limit:
            row={'epoch':epoch,'train_noise_loss':total/len(x),'train_wmape':wmape(y,model.predict(x,parent),model.index)}
            if not refit:
                value=wmape(selection_y,model.predict(qx,qparent),model.index);row['selection_wmape']=value
                if value<best:best=value;chosen=epoch;best_state=copy.deepcopy(model.network.state_dict());stale=0
                else:stale+=5
            else:row['stage']='fixed_epoch_refit_no_selection_labels'
            curves.append(row)
            if not refit and epoch>=20 and stale>=30:break
    if refit:settings=dict(selected_settings);model.enabled=bool(settings['enabled'])
    else:
        model.network.load_state_dict(best_state);model.enabled=chosen>0;settings={'enabled':model.enabled,'epochs':chosen}
    return {'model':model,'prediction':model.predict(qx,qparent),'train_prediction':model.predict(x,parent),
            'curves':curves,'selected_settings':settings,'selected_iterations':settings['epochs']}
