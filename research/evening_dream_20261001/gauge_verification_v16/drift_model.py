"""Change supervision to lawful row-excluding teacher-size differences.

Teachers exclude the same FIT query row at three training sizes. Fit the local
slope of their predictions against sqrt(N/m); its negative is a pseudo-target
for removing finite-size prediction drift. This empirical extrapolation law is
a hypothesis, not a proven bias law. Query labels and official scores are absent.
"""
import copy
import numpy as np
import torch
from torch import nn
from common import disjoint
from expert_model import ExpertModel
from factor_model import FactorNet
from residual import wmape

DOMAINS={'family':['drift_product','drift_attention'],'input':['raw_only','teacher_contrast'],
         'supervision':['teacher_difference','truth_residual'],'pc':[False,True]}
DEFAULT={'family':'drift_product','input':'teacher_contrast','supervision':'teacher_difference','pc':False}


def critic(g):
    if set(g)!=set(DOMAINS) or any(g[k] not in v for k,v in DOMAINS.items()):raise ValueError('Undeclared teacher-drift instruction')


def teacher_slope(parents,sizes,total):
    """All arrays have three aligned row-excluding teacher-view blocks."""
    p=parents.reshape(3,-1);rho=np.sqrt(total/sizes.reshape(3,-1))
    centered=rho-rho.mean(0,keepdims=True);den=(centered**2).sum(0)
    if (den<1e-6).any():raise ValueError('Distinct lawful teacher sizes required')
    return (centered*(p-p.mean(0,keepdims=True))).sum(0)/den


class DriftModel(ExpertModel):
    def __init__(self,g,d,seed):
        critic(g)
        super().__init__({'family':'expert_gate','head':'mixture','supervision':'absolute','pc':False},d,seed)
        self.graph=dict(g);x,y,p,parts,ids,sizes=self.training
        slope=teacher_slope(p,sizes,self.total_fit);self.teacher_slope=slope.copy()
        self.error_scale=max(float(slope.std()),.1)
        raw=self.drift_features(x,p,parts,sizes);self.drift_center=raw.mean(0);self.drift_scale=np.maximum(raw.std(0),1e-5)
        self.tx=torch.tensor(self.drift_normalized(x,p,parts,sizes),dtype=torch.float32)
        self.rho=torch.tensor(np.sqrt(self.total_fit/sizes),dtype=torch.float32)
        if g['supervision']=='teacher_difference':target=np.tile(-slope,3)/self.error_scale
        else:target=(y-p)/np.sqrt(self.total_fit/sizes)/self.error_scale
        self.ty=torch.tensor(target,dtype=torch.float32)
        self.truth_residual=torch.tensor((y-p)/self.error_scale,dtype=torch.float32)
        torch.manual_seed(seed)
        self.net=FactorNet({'family':'factor_attention' if g['family']=='drift_attention' else 'factor_product','pc':g['pc']},raw.shape[1])

    def drift_features(self,x,p,parts,sizes):
        raw=np.c_[x,p,np.log(self.total_fit/np.broadcast_to(sizes,len(x)))]
        return np.c_[raw,parts-p[:,None]] if self.graph['input']=='teacher_contrast' else raw

    def drift_normalized(self,x,p,parts,sizes):
        return np.clip((self.drift_features(x,p,parts,sizes)-self.drift_center)/self.drift_scale,-8,8)

    def correction(self,x,p,parts,sizes=None):
        sizes=self.total_fit if sizes is None else sizes
        a=self.drift_normalized(x,p,parts,sizes);self.net.eval()
        with torch.enable_grad():out=self.net.infer(torch.tensor(a,dtype=torch.float32),False)[0].detach().numpy()
        return out*self.error_scale*np.sqrt(self.total_fit/np.broadcast_to(sizes,len(x)))


def optimize(m,steps,callback=None,seed=20261001):
    rng=torch.Generator().manual_seed(seed+11);opt=torch.optim.AdamW(m.net.parameters(),lr=.001,weight_decay=.01)
    for step in range(1,steps+1):
        rows=torch.randint(m.total_fit,(64,),generator=rng);ix=torch.cat([rows+k*m.total_fit for k in range(3)])
        xx,zz=m.tx[ix],m.ty[ix];mask=(torch.rand(xx.shape,generator=rng)>.15).float();m.net.train()
        out,h,direct,state=m.net.infer(xx,True,xx*mask)
        loss=(out-zz).abs().mean()+.25*(direct-zz).abs().mean()
        if m.graph['pc']:loss=loss+.05*(m.net.decoder(h)-xx).square().mean()
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.net.parameters(),2.);opt.step()
        if callback and (step%50==0 or step==steps):callback(step)


def fit(g,d,seed,steps=300):
    m=DriftModel(g,{k:v for k,v in d.items() if k.startswith(('fit_','aug_'))},seed)
    q,qy,qp,parts,ids=[d['query_'+k] for k in ('x','y','parent','parts','ids')]
    disjoint(m.ids,ids);best=wmape(qy,qp);control=wmape(qy,d['reference_prediction']);chosen=0;mix=0.;state=None
    curves=[{'step':0,'selection_wmape':best,'mix':0.,'parent_control':True}]
    def check(step):
        nonlocal best,chosen,mix,state
        correction=m.correction(q,qp,parts);scores=[(a,wmape(qy,np.maximum(qp+a*correction,1e-6))) for a in (0.,.25,.5,1.)]
        alpha,value=min(scores,key=lambda t:t[1]);nza,nz=min(scores[1:],key=lambda t:t[1]);m.net.eval()
        with torch.enable_grad():out,h,direct,z=m.net.infer(m.tx,False)
        curves.append({'step':step,'selection_wmape':value,'mix':alpha,'best_nonzero_wmape':nz,'best_nonzero_mix':nza,
            'training_supervision_mae':float((out-m.ty).abs().mean().detach()*m.error_scale),
            'training_true_residual_mae_diagnostic_only':float((out*m.rho-m.truth_residual).abs().mean().detach()*m.error_scale),
            'training_latent_PC_step_norm':float((z-h).square().mean().sqrt().detach()),
            'training_diagnostic_not_neural_OOF':True})
        if value<best-1e-7:best=value;chosen=step;mix=alpha;state=copy.deepcopy(m.net.state_dict())
    optimize(m,steps,check,seed)
    if state is not None:m.net.load_state_dict(state)
    m.mix=mix;pred=m.predict(q,qp,parts,ids);nz=min(c['best_nonzero_wmape'] for c in curves if not c.get('parent_control'))
    return m,{'selected_steps':chosen,'mix':mix,'curves':curves,'search_wmape':wmape(qy,pred),'parent_wmape':wmape(qy,qp),
        'matched_stronger_local_history_wmape':control,'score_delta_vs_same_nested_T2':50*(wmape(qy,qp)-wmape(qy,pred)),
        'score_delta_vs_same_inner_stronger_history':50*(control-wmape(qy,pred)),
        'nonzero_delta_vs_same_nested_T2':50*(wmape(qy,qp)-nz),'nonzero_delta_vs_same_inner_stronger_history':50*(control-nz),
        'teacher_difference_optimizer_uses_FIT_truth':g['supervision']!='teacher_difference',
        'finite_size_drift_law_is_unproven_hypothesis':True,'query_labels_in_training':False,'query_labels_in_inference':False}
