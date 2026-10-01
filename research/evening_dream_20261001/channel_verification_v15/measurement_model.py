"""Explicit latent-Time measurement model with lawful cross-fitted expert errors.

Expert i = latent Time + conditional bias_i + correlated observation noise.
Unlike the previous generic decoder, the latent coordinate has a fixed coefficient
in every measurement channel; reconstruction cannot simply ignore that coordinate.
Gaussian energy has an exact MAP readout; the alternative Laplace energy uses an
exact weighted median. All bias/noise/prior supervision is FIT-only.
"""
import copy
import numpy as np
import torch
from torch import nn
from common import disjoint
from expert_model import ExpertModel
from residual import wmape

DOMAINS={'family':['measurement_gate','measurement_attention'],
         'head':['joint_energy','debiased_median'],'input':['condition_only','observed_contrast']}
DEFAULT={'family':'measurement_gate','head':'joint_energy','input':'condition_only'}

def critic(g):
    if set(g)!=set(DOMAINS) or any(g[k] not in v for k,v in DOMAINS.items()):raise ValueError('Undeclared measurement instruction')

def gaussian_nll(error,diag,shared):
    precision=diag.reciprocal();sum_precision=precision.sum(1)
    quadratic=(error.square()*precision).sum(1)-shared*(error*precision).sum(1).square()/(1+shared*sum_precision)
    logdet=diag.log().sum(1)+torch.log1p(shared*sum_precision)
    return .5*(quadratic+logdet)

def gaussian_map(corrected,diag,shared,prior,prior_var):
    precision=diag.reciprocal();total=precision.sum(1);center=(corrected*precision).sum(1)/total
    observation_var=total.reciprocal()+shared;po=observation_var.reciprocal();pp=prior_var.reciprocal()
    return (po*center+pp*prior)/(po+pp),pp/(po+pp)

def weighted_median(values,weights):
    ordered,ix=values.sort(1);w=weights.gather(1,ix)
    at=(w.cumsum(1)>=w.sum(1,keepdim=True)/2).long().argmax(1)
    return ordered.gather(1,at[:,None])[:,0]

class MeasurementNet(nn.Module):
    def __init__(self,g,center,scale,error_scale):
        super().__init__();self.g=dict(g)
        self.context=nn.Sequential(nn.Linear(24,32),nn.GELU(),nn.Linear(32,32),nn.GELU())
        if g['input']=='observed_contrast':self.observed=nn.Sequential(nn.Linear(8,32),nn.Tanh())
        if g['family']=='measurement_attention':
            self.token=nn.Linear(1,16);self.role=nn.Parameter(torch.randn(8,16)*.02);self.condition=nn.Linear(32,16)
            self.attention=nn.TransformerEncoderLayer(16,2,32,dropout=0.,batch_first=True,norm_first=True)
            self.pool=nn.Linear(16,32);self.token_bias=nn.Linear(16,1)
            nn.init.zeros_(self.token_bias.weight);nn.init.zeros_(self.token_bias.bias)
        self.bias=nn.Linear(32,8);self.scale_head=nn.Linear(32,8)
        self.prior=nn.Linear(32,1);self.prior_scale=nn.Linear(32,1);self.shared=nn.Linear(32,1)
        for layer in (self.bias,self.prior):nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
        for layer in (self.scale_head,self.prior_scale,self.shared):nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
        self.register_buffer('bank_center',torch.tensor(center[-8:]/error_scale,dtype=torch.float32))
        self.register_buffer('bank_scale',torch.tensor(scale[-8:]/error_scale,dtype=torch.float32))
    def bank(self,x):return x[:,-8:]*self.bank_scale+self.bank_center
    def infer(self,x):
        h=self.context(x[:,:24]);tokens=None
        if self.g['input']=='observed_contrast':h=h+self.observed(x[:,-8:])
        if self.g['family']=='measurement_attention':
            observed=x[:,-8:,None] if self.g['input']=='observed_contrast' else torch.zeros_like(x[:,-8:,None])
            tokens=self.attention(self.token(observed)+self.role[None]+self.condition(h)[:,None,:]);h=h+self.pool(tokens.mean(1))
        bias=self.bias(h)
        if tokens is not None:bias=bias+self.token_bias(tokens)[:,:,0]
        sigma=nn.functional.softplus(self.scale_head(h))+.05;diag=sigma.square()+.05
        shared=nn.functional.softplus(self.shared(h)[:,0]).square()+.001
        prior=self.prior(h)[:,0];prior_sigma=nn.functional.softplus(self.prior_scale(h)[:,0])+.05
        prior_var=prior_sigma.square()+.05;bank=self.bank(x);corrected=bank-bias
        if self.g['head']=='joint_energy':pred,fraction=gaussian_map(corrected,diag,shared,prior,prior_var)
        else:
            values=torch.cat([corrected,prior[:,None]],1);weights=torch.cat([sigma.reciprocal(),prior_sigma[:,None].reciprocal()],1)
            pred=weighted_median(values,weights);fraction=weights[:,-1]/weights.sum(1)
        return {'prediction':pred,'bank':bank,'bias':bias,'sigma':sigma,'diag':diag,'shared':shared,
            'prior':prior,'prior_sigma':prior_sigma,'prior_var':prior_var,'prior_fraction':fraction}

class MeasurementModel(ExpertModel):
    def __init__(self,g,d,seed):
        critic(g)
        # Reuse only audited pairing/preprocessing/exclusion utilities. The old
        # expert gate and its ranking objective are replaced, never optimized.
        super().__init__({'family':'expert_gate','head':'mixture','supervision':'absolute','pc':False},d,seed)
        self.graph=dict(g);torch.manual_seed(seed);self.net=MeasurementNet(g,self.center,self.scale,self.error_scale)
    def correction(self,x,p,parts,sizes=None):
        a=self.normalized(x,p,parts,self.total_fit if sizes is None else sizes);self.net.eval()
        with torch.no_grad():return self.net.infer(torch.tensor(a,dtype=torch.float32))['prediction'].numpy()*self.error_scale

def optimize(m,steps,callback=None,seed=20261001):
    rng=torch.Generator().manual_seed(seed+11);opt=torch.optim.AdamW(m.net.parameters(),lr=.001,weight_decay=.01)
    for step in range(1,steps+1):
        rows=torch.randint(m.total_fit,(64,),generator=rng);ix=torch.cat([rows+k*m.total_fit for k in range(3)])
        xx,zz=m.tx[ix],m.ty[ix];m.net.train();s=m.net.infer(xx);error=s['bank']-zz[:,None]-s['bias']
        if m.graph['head']=='joint_energy':
            nll=gaussian_nll(error,s['diag'],s['shared']).mean()/8
            prior_nll=.5*(s['prior_var'].log()+(zz-s['prior']).square()/s['prior_var']).mean()
        else:
            nll=(error.abs()/s['sigma']+(2*s['sigma']).log()).mean()
            prior_nll=((zz-s['prior']).abs()/s['prior_sigma']+(2*s['prior_sigma']).log()).mean()
        loss=(s['prediction']-zz).abs().mean()+.1*nll+.1*prior_nll
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.net.parameters(),2.);opt.step()
        if callback and (step%50==0 or step==steps):callback(step)

def fit(g,d,seed,steps=300):
    m=MeasurementModel(g,{k:v for k,v in d.items() if k.startswith(('fit_','aug_'))},seed)
    q,qy,qp,parts,ids=[d['query_'+k] for k in ('x','y','parent','parts','ids')]
    disjoint(m.ids,ids);best=wmape(qy,qp);control=wmape(qy,d['reference_prediction']);chosen=0;mix=0.;state=None
    curves=[{'step':0,'selection_wmape':best,'mix':0.,'parent_control':True}]
    def check(step):
        nonlocal best,chosen,mix,state
        correction=m.correction(q,qp,parts);scores=[(a,wmape(qy,np.maximum(qp+a*correction,1e-6))) for a in (0.,.25,.5,1.)]
        alpha,value=min(scores,key=lambda t:t[1]);nza,nz=min(scores[1:],key=lambda t:t[1]);m.net.eval()
        with torch.no_grad():s=m.net.infer(m.tx)
        curves.append({'step':step,'selection_wmape':value,'mix':alpha,'best_nonzero_wmape':nz,'best_nonzero_mix':nza,
            'training_residual_mae':float((s['prediction']-m.ty).abs().mean()*m.error_scale),
            'training_measurement_bias_error_mae':float((s['bank']-m.ty[:,None]-s['bias']).abs().mean()*m.error_scale),
            'mean_prior_precision_fraction':float(s['prior_fraction'].mean()),
            'mean_shared_variance_normalized':float(s['shared'].mean()),'mean_expert_sigma_normalized':float(s['sigma'].mean()),
            'training_diagnostic_not_neural_OOF':True})
        if value<best-1e-7:best=value;chosen=step;mix=alpha;state=copy.deepcopy(m.net.state_dict())
    optimize(m,steps,check,seed)
    if state is not None:m.net.load_state_dict(state)
    m.mix=mix;pred=m.predict(q,qp,parts,ids);nz=min(c['best_nonzero_wmape'] for c in curves if not c.get('parent_control'))
    return m,{'selected_steps':chosen,'mix':mix,'curves':curves,'search_wmape':wmape(qy,pred),'parent_wmape':wmape(qy,qp),
        'matched_stronger_local_history_wmape':control,'score_delta_vs_same_nested_T2':50*(wmape(qy,qp)-wmape(qy,pred)),
        'score_delta_vs_same_inner_stronger_history':50*(control-wmape(qy,pred)),
        'nonzero_delta_vs_same_nested_T2':50*(wmape(qy,qp)-nz),'nonzero_delta_vs_same_inner_stronger_history':50*(control-nz),
        'reward_reference_is_stronger_of_actual_paired_mean_and_previous_expert':True,
        'measurement_bias_noise_prior_supervision_only_FIT':True,'query_labels_in_training':False,'query_labels_in_inference':False}
