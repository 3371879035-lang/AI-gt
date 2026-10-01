"""Query-conditioned context geometry from lawful product expert Jacobians.

Jacobians are computed from hash-verified, FIT-only model artifacts, never
query targets. Uniform geometry is an exact control of the prior local model.
This is sensitivity of six product experts, not a derivative of all of T2.
"""
import copy
import numpy as np
import torch
from torch import nn
from common import disjoint
from local_context_model import LocalModel,neighbors
from sensitivity_net import SensitivityNet
from residual import wmape

DOMAINS={'family':['table_product','table_attention'],'target':['residual','time'],'geometry':['uniform','sensitivity']}
DEFAULT=dict(family='table_product',target='residual',geometry='sensitivity')
def critic(g):
    if set(g)!=set(DOMAINS) or any(g[k] not in v for k,v in DOMAINS.items()):raise ValueError('Undeclared sensitivity-context graph')

def importance(qj,mj,scale):
    weights=(np.abs(qj[:,None,:])+np.abs(mj[None,:,:]))*scale[None,None,:]
    weights=weights/np.maximum(weights.sum(2,keepdims=True),1e-8)
    # Declared smoothing prevents degenerate all-zero sensitivities.
    return weights+.01/weights.shape[2]

def selection(q,s,qj,sj,scale,geometry):
    if geometry=='uniform':return neighbors(q,s,32)[0]
    w=importance(qj,sj,scale);distance=((q[:,None,:22]-s[None,:,:22])**2*w).sum(2)
    return np.argsort(distance,axis=1)[:,:min(32,len(s))]

class SensitivityModel(LocalModel):
    def __init__(self,g,d,seed):
        critic(g);mapped=dict(family=g['family'],target=g['target'],pc=True)
        super().__init__(mapped,d,seed);self.graph=dict(g);self.full_sensitivity=d['fit_sensitivity'].copy();self.episode_tensors=[]
        if self.full_sensitivity.shape!=(len(self.ids),22) or not np.isfinite(self.full_sensitivity).all():raise ValueError('Invalid FIT sensitivity')
        for e,(q,mem) in enumerate(self.episodes):
            qj=d[f'e{e}_query_sensitivity'];sj=d[f'e{e}_memory_sensitivity']
            if qj.shape!=(len(q[0]),22) or sj.shape!=(len(mem[0]),22):raise ValueError('Episode sensitivity alignment')
            qa=self.inputs(self.normalized(q[0],q[2],q[3],q[5]));ma=self.inputs(self.normalized(mem[0],mem[2],mem[3],mem[5]))
            ix=selection(qa,ma,qj,sj,self.scale[:22],g['geometry'])
            qr=self.target(q[1],q[2]);mr=self.target(mem[1],mem[2])
            self.episode_tensors.append(tuple(torch.tensor(a,dtype=torch.long if i==4 else torch.float32) for i,a in enumerate((qa,ma,qr,mr,ix,qj,sj))))
        torch.manual_seed(seed);self.net=SensitivityNet(mapped);self.feedback=[]
    def weights(self,qj,sj):
        if self.graph['geometry']=='uniform':return None
        w=(qj.abs()[:,None,:]+sj.abs())*torch.tensor(self.scale[:22],dtype=qj.dtype)[None,None,:]
        return w/w.sum(2,keepdim=True).clamp_min(1e-8)+.01/22
    def correction(self,x,p,parts,sizes=None,sensitivity=None):
        if sensitivity is None or np.asarray(sensitivity).shape!=(len(x),22):raise ValueError('Lawful query model sensitivity required')
        mem=self.full_memory;self.net.eval();q=self.inputs(self.normalized(x,p,parts,self.total_fit if sizes is None else sizes))
        support=self.inputs(self.normalized(mem[0],mem[2],mem[3],mem[5]));ix=selection(q,support,sensitivity,self.full_sensitivity,self.scale[:22],self.graph['geometry'])
        r=self.target(mem[1],mem[2]);pieces=[]
        for start in range(0,len(q),64):
            sub=ix[start:start+64];qj=torch.tensor(sensitivity[start:start+64],dtype=torch.float32);sj=torch.tensor(self.full_sensitivity[sub],dtype=torch.float32)
            with torch.enable_grad():out=self.net(torch.tensor(q[start:start+64],dtype=torch.float32),torch.tensor(support[sub],dtype=torch.float32),torch.tensor(r[sub],dtype=torch.float32),sensitivity=self.weights(qj,sj))[0]
            pieces.append(out.detach().numpy())
        out=np.concatenate(pieces)
        return out*self.time_scale+self.time_center-p if self.graph['target']=='time' else out*self.error_scale
    def predict(self,x,p,parts,ids,sensitivity):
        disjoint(self.ids,ids)
        if self.mix==0:return np.asarray(p).copy()
        return np.maximum(p+self.mix*self.correction(x,p,parts,sensitivity=sensitivity),1e-6)

def optimize(m,steps,callback=None,seed=20261001):
    rng=torch.Generator().manual_seed(seed+11);opt=torch.optim.AdamW(m.net.parameters(),lr=.001,weight_decay=.01)
    scale=m.time_scale if m.graph['target']=='time' else m.error_scale
    for step in range(1,steps+1):
        e=int(torch.randint(3,(1,),generator=rng));q,mem,qr,mr,near,qj,sj=m.episode_tensors[e]
        rows=torch.randint(len(q),(32,),generator=rng);mi=near[rows];m.net.train()
        out,recon,movement,entropy,change=m.net(q[rows],mem[mi],mr[mi],True,rng,sensitivity=m.weights(qj[rows],sj[mi]))
        mae=(out-qr[rows]).abs().mean();loss=mae+.05*recon
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.net.parameters(),2.);opt.step()
        m.feedback.append(dict(step=step,training_episode_time_mae=float(mae.detach()*scale),reconstruction_mse=float(recon.detach()),latent_PC_step_norm=float(movement.detach()),context_weight_entropy=float(entropy.detach()),context_innovation_std=float(change.detach())))
        if callback and (step%50==0 or step==steps):callback(step)

def fit(g,d,seed,steps=300):
    training={k:v for k,v in d.items() if k.startswith(('fit_','aug_','e0_','e1_','e2_')) or k=='episode_count'}
    m=SensitivityModel(g,training,seed);q,qy,qp,parts,ids,jac=[d['query_'+k] for k in ('x','y','parent','parts','ids','sensitivity')];disjoint(m.ids,ids)
    best=wmape(qy,qp);control=wmape(qy,d['reference_prediction']);chosen=0;mix=0.;state=None;curves=[dict(step=0,selection_wmape=best,mix=0.,parent_control=True)]
    def check(step):
        nonlocal best,chosen,mix,state
        c=m.correction(q,qp,parts,sensitivity=jac);scores=[(a,wmape(qy,np.maximum(qp+a*c,1e-6))) for a in (0.,.25,.5,1.)]
        alpha,value=min(scores,key=lambda t:t[1]);nza,nz=min(scores[1:],key=lambda t:t[1]);feedback=m.feedback[-50:]
        diag={k:float(np.mean([f[k] for f in feedback])) for k in feedback[0] if k!='step'}
        curves.append(dict(step=step,selection_wmape=value,mix=alpha,best_nonzero_wmape=nz,best_nonzero_mix=nza,query_correction_std=float(c.std()),training_diagnostic_not_neural_OOF=True,**diag))
        if value<best-1e-7:best=value;chosen=step;mix=alpha;state=copy.deepcopy(m.net.state_dict())
    optimize(m,steps,check,seed)
    if state is not None:m.net.load_state_dict(state)
    m.mix=mix;pred=m.predict(q,qp,parts,ids,jac);nz=min(c['best_nonzero_wmape'] for c in curves if not c.get('parent_control'))
    return m,dict(selected_steps=chosen,mix=mix,curves=curves,search_wmape=wmape(qy,pred),parent_wmape=wmape(qy,qp),matched_stronger_local_history_wmape=control,score_delta_vs_same_nested_T2=50*(wmape(qy,qp)-wmape(qy,pred)),score_delta_vs_same_inner_stronger_history=50*(control-wmape(qy,pred)),nonzero_delta_vs_same_nested_T2=50*(wmape(qy,qp)-nz),nonzero_delta_vs_same_inner_stronger_history=50*(control-nz),external_query_labels_in_training=False,query_labels_in_inference=False,teacher_sensitivity_is_not_a_label=True,external_pretraining_used=False)
