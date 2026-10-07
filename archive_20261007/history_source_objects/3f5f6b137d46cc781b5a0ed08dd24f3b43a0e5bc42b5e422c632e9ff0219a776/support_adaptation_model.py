"""Differentiable local head adaptation on lawful nested FIT support labels.

The shared encoder and 17-parameter head initialization are meta-trained using
FIT episode queries. At inference each query gets a fresh local head state;
three differentiable smooth-L1 updates see support targets only. Shared model
weights are never updated at inference. No query target enters this function.
"""
import copy
import numpy as np
import torch
from torch import nn
from common import disjoint
from local_context_model import LocalModel,neighbors
from factor_model import FactorNet
from residual import wmape

DOMAINS={'family':['meta_product','meta_attention'],'target':['residual','time'],'adaptation':['fixed','gradient']}
DEFAULT=dict(family='meta_product',target='residual',adaptation='gradient')
def critic(g):
    if set(g)!=set(DOMAINS) or any(g[k] not in v for k,v in DOMAINS.items()):raise ValueError('Undeclared support-adaptation graph')

class MetaNet(nn.Module):
    def __init__(self,g):
        super().__init__();self.g=dict(g)
        self.encoder=FactorNet(dict(family='factor_attention' if g['family']=='meta_attention' else 'factor_product',pc=True),32)
        self.projection=nn.Linear(16,8);self.theta=nn.Parameter(torch.zeros(17));self.log_step=nn.Parameter(torch.full((3,),-2.))
    @staticmethod
    def head(features,theta):
        return (torch.tanh(features+theta[:,None,8:16])*theta[:,None,:8]).sum(2)+theta[:,None,16]
    @staticmethod
    def support_energy(features,theta,r,weights):
        error=MetaNet.head(features,theta)-r
        return ((error.square()+.05**2).sqrt()*weights).sum(1)
    def adapt(self,features,r,weights,training=False):
        n=len(features);theta=self.theta[None].expand(n,-1).clone()
        if not training:theta=theta.detach().requires_grad_(True)
        initial=theta;before=self.support_energy(features,theta,r,weights)
        if self.g['adaptation']=='gradient':
            for k in range(3):
                energy=self.support_energy(features,theta,r,weights)
                grad=torch.autograd.grad(energy.sum(),theta,create_graph=training)[0]
                theta=theta-nn.functional.softplus(self.log_step[k])*grad
        after=self.support_energy(features,theta,r,weights)
        return theta,before,after,(theta-initial).square().mean().sqrt()
    def forward(self,q,s,r,training=False,rng=None):
        n,k,d=s.shape;flat=s.reshape(-1,d)
        qm=q*(torch.rand(q.shape,generator=rng)>.15).float() if training else None
        sm=flat*(torch.rand(flat.shape,generator=rng)>.15).float() if training else None
        _,qh,_,qz=self.encoder.infer(q,training,qm);_,mh,_,mz=self.encoder.infer(flat,training,sm)
        qfeatures=self.projection(qz);features=self.projection(mz).reshape(n,k,8)
        distance=(s[:,:,:22]-q[:,None,:22]).square().mean(2);weights=(-distance).softmax(1)
        theta,before,after,movement=self.adapt(features,r,weights,training)
        prediction=self.head(qfeatures[:,None,:],theta)[:,0]
        rec=((self.encoder.decoder(qh)-q).square().mean()+(self.encoder.decoder(mh)-flat).square().mean())/2
        pc_movement=((qz-qh).square().mean()+(mz-mh).square().mean()).sqrt()
        return prediction,rec,pc_movement,before.mean(),after.mean(),movement

class SupportModel(LocalModel):
    def __init__(self,g,d,seed):
        critic(g);mapped=dict(family='table_attention' if g['family']=='meta_attention' else 'table_product',target=g['target'],pc=True)
        super().__init__(mapped,d,seed);self.graph=dict(g);torch.manual_seed(seed);self.net=MetaNet(g);self.feedback=[]
    def correction(self,x,p,parts,sizes=None):
        mem=self.full_memory;self.net.eval()
        q=self.inputs(self.normalized(x,p,parts,self.total_fit if sizes is None else sizes));support=self.inputs(self.normalized(mem[0],mem[2],mem[3],mem[5]))
        ix,_=neighbors(q,support,32);r=self.target(mem[1],mem[2]);pieces=[]
        for start in range(0,len(q),64):
            sub=ix[start:start+64]
            with torch.enable_grad():out=self.net(torch.tensor(q[start:start+64],dtype=torch.float32),torch.tensor(support[sub],dtype=torch.float32),torch.tensor(r[sub],dtype=torch.float32))[0]
            pieces.append(out.detach().numpy())
        out=np.concatenate(pieces)
        return out*self.time_scale+self.time_center-p if self.graph['target']=='time' else out*self.error_scale

def optimize(m,steps,callback=None,seed=20261001):
    rng=torch.Generator().manual_seed(seed+11);opt=torch.optim.AdamW(m.net.parameters(),lr=.001,weight_decay=.01)
    scale=m.time_scale if m.graph['target']=='time' else m.error_scale
    for step in range(1,steps+1):
        e=int(torch.randint(3,(1,),generator=rng));q,mem,qr,mr,near=m.episode_tensors[e]
        rows=torch.randint(len(q),(32,),generator=rng);mi=near[rows];m.net.train()
        out,recon,pc,before,after,movement=m.net(q[rows],mem[mi],mr[mi],True,rng)
        mae=(out-qr[rows]).abs().mean();loss=mae+.05*recon
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.net.parameters(),2.);opt.step()
        m.feedback.append(dict(step=step,training_episode_time_mae=float(mae.detach()*scale),reconstruction_mse=float(recon.detach()),latent_PC_step_norm=float(pc.detach()),support_energy_before=float(before.detach()*scale),support_energy_after=float(after.detach()*scale),local_head_update_norm=float(movement.detach()),learned_adaptation_rate=float(nn.functional.softplus(m.net.log_step).mean().detach())))
        if callback and (step%50==0 or step==steps):callback(step)

def fit(g,d,seed,steps=300):
    training={k:v for k,v in d.items() if k.startswith(('fit_','aug_','e0_','e1_','e2_')) or k=='episode_count'}
    m=SupportModel(g,training,seed);q,qy,qp,parts,ids=[d['query_'+k] for k in ('x','y','parent','parts','ids')];disjoint(m.ids,ids)
    best=wmape(qy,qp);control=wmape(qy,d['reference_prediction']);chosen=0;mix=0.;state=None;curves=[dict(step=0,selection_wmape=best,mix=0.,parent_control=True)]
    def check(step):
        nonlocal best,chosen,mix,state
        c=m.correction(q,qp,parts);scores=[(a,wmape(qy,np.maximum(qp+a*c,1e-6))) for a in (0.,.25,.5,1.)]
        alpha,value=min(scores,key=lambda t:t[1]);nza,nz=min(scores[1:],key=lambda t:t[1]);feedback=m.feedback[-50:]
        diag={k:float(np.mean([f[k] for f in feedback])) for k in feedback[0] if k!='step'}
        curves.append(dict(step=step,selection_wmape=value,mix=alpha,best_nonzero_wmape=nz,best_nonzero_mix=nza,query_correction_std=float(c.std()),training_diagnostic_not_neural_OOF=True,**diag))
        if value<best-1e-7:best=value;chosen=step;mix=alpha;state=copy.deepcopy(m.net.state_dict())
    optimize(m,steps,check,seed)
    if state is not None:m.net.load_state_dict(state)
    m.mix=mix;pred=m.predict(q,qp,parts,ids);nz=min(c['best_nonzero_wmape'] for c in curves if not c.get('parent_control'))
    return m,dict(selected_steps=chosen,mix=mix,curves=curves,search_wmape=wmape(qy,pred),parent_wmape=wmape(qy,qp),matched_stronger_local_history_wmape=control,score_delta_vs_same_nested_T2=50*(wmape(qy,qp)-wmape(qy,pred)),score_delta_vs_same_inner_stronger_history=50*(control-wmape(qy,pred)),nonzero_delta_vs_same_nested_T2=50*(wmape(qy,qp)-nz),nonzero_delta_vs_same_inner_stronger_history=50*(control-nz),external_query_labels_in_training=False,query_labels_in_inference=False,shared_weights_updated_at_inference=False,only_legal_FIT_support_targets_adapt_local_head=True,external_pretraining_used=False)
