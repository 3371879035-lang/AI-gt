"""Label-conditioned joint support/query rows; query target slot is absent.

Both controls have the same two row blocks, parameters and initialization.
Only attention topology differs: query-only keeps each support row isolated;
joint lets labeled supports interact so the second block's query sees their
contextual updates. Two blocks serve this mechanism, not a depth sweep.
"""
import copy
import numpy as np
import torch
from torch import nn
from common import disjoint
from local_context_model import LocalModel,neighbors
from factor_model import FactorNet
from residual import wmape

DOMAINS={'family':['joint_product','joint_attention'],'target':['residual','time'],'row_program':['query_only','joint']}
DEFAULT=dict(family='joint_product',target='residual',row_program='joint')
def critic(g):
    if set(g)!=set(DOMAINS) or any(g[k] not in v for k,v in DOMAINS.items()):raise ValueError('Undeclared joint-row graph')

class RowNet(nn.Module):
    def __init__(self,g):
        super().__init__();self.g=dict(g)
        self.encoder=FactorNet(dict(family='factor_attention' if g['family']=='joint_attention' else 'factor_product',pc=True),32)
        self.label=nn.Linear(1,16,bias=False);self.role=nn.Parameter(torch.randn(2,16)*.02)
        self.rows=nn.ModuleList([nn.TransformerEncoderLayer(16,2,32,dropout=0.,batch_first=True,norm_first=True) for _ in range(2)])
        self.head=nn.Linear(16,1);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
    @staticmethod
    def label_slots(r):return torch.cat([torch.zeros_like(r[:,:1]),r],1)
    def make_tokens(self,qz,mz,r):
        slots=self.label_slots(r)
        tokens=torch.cat([qz[:,None,:],mz],1)+self.label(slots[:,:,None])
        roles=torch.cat([self.role[0:1],self.role[1:2].expand(mz.shape[1],-1)],0)
        return tokens+roles[None]
    def forward(self,q,s,r,training=False,rng=None):
        n,k,d=s.shape;flat=s.reshape(-1,d)
        qm=q*(torch.rand(q.shape,generator=rng)>.15).float() if training else None
        sm=flat*(torch.rand(flat.shape,generator=rng)>.15).float() if training else None
        _,qh,_,qz=self.encoder.infer(q,training,qm);_,mh,_,mz=self.encoder.infer(flat,training,sm)
        tokens=self.make_tokens(qz,mz.reshape(n,k,16),r);mask=None
        if self.g['row_program']=='query_only':
            mask=torch.ones((k+1,k+1),dtype=torch.bool,device=q.device);mask[0]=False
            ids=torch.arange(1,k+1,device=q.device);mask[ids,ids]=False
        for block in self.rows:tokens=block(tokens,src_mask=mask)
        prediction=self.head(tokens[:,0])[:,0]
        rec=((self.encoder.decoder(qh)-q).square().mean()+(self.encoder.decoder(mh)-flat).square().mean())/2
        movement=((qz-qh).square().mean()+(mz-mh).square().mean()).sqrt()
        contextual_change=(tokens[:,0]-qz).square().mean().sqrt()
        support_dispersion=tokens[:,1:].std(1,unbiased=False).mean()
        return prediction,rec,movement,contextual_change,support_dispersion

class JointRowModel(LocalModel):
    def __init__(self,g,d,seed):
        critic(g);mapped=dict(family='table_attention' if g['family']=='joint_attention' else 'table_product',target=g['target'],pc=True)
        super().__init__(mapped,d,seed);self.graph=dict(g);torch.manual_seed(seed);self.net=RowNet(g);self.feedback=[]

def optimize(m,steps,callback=None,seed=20261001):
    rng=torch.Generator().manual_seed(seed+11);opt=torch.optim.AdamW(m.net.parameters(),lr=.001,weight_decay=.01)
    scale=m.time_scale if m.graph['target']=='time' else m.error_scale
    for step in range(1,steps+1):
        e=int(torch.randint(3,(1,),generator=rng));q,mem,qr,mr,near=m.episode_tensors[e]
        rows=torch.randint(len(q),(32,),generator=rng);mi=near[rows];m.net.train()
        out,recon,movement,context,dispersion=m.net(q[rows],mem[mi],mr[mi],True,rng)
        mae=(out-qr[rows]).abs().mean();loss=mae+.05*recon
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.net.parameters(),2.);opt.step()
        m.feedback.append(dict(step=step,training_episode_time_mae=float(mae.detach()*scale),reconstruction_mse=float(recon.detach()),latent_PC_step_norm=float(movement.detach()),query_context_update_norm=float(context.detach()),contextual_support_dispersion=float(dispersion.detach())))
        if callback and (step%50==0 or step==steps):callback(step)

def fit(g,d,seed,steps=300):
    training={k:v for k,v in d.items() if k.startswith(('fit_','aug_','e0_','e1_','e2_')) or k=='episode_count'}
    m=JointRowModel(g,training,seed);q,qy,qp,parts,ids=[d['query_'+k] for k in ('x','y','parent','parts','ids')];disjoint(m.ids,ids)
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
    return m,dict(selected_steps=chosen,mix=mix,curves=curves,search_wmape=wmape(qy,pred),parent_wmape=wmape(qy,qp),matched_stronger_local_history_wmape=control,score_delta_vs_same_nested_T2=50*(wmape(qy,qp)-wmape(qy,pred)),score_delta_vs_same_inner_stronger_history=50*(control-wmape(qy,pred)),nonzero_delta_vs_same_nested_T2=50*(wmape(qy,qp)-nz),nonzero_delta_vs_same_inner_stronger_history=50*(control-nz),external_query_labels_in_training=False,query_labels_in_inference=False,query_label_slot_fixed_zero_unknown=True,known_label_tokens_are_FIT_support_only=True,query_only_and_joint_have_equal_parameter_counts=True,external_pretraining_used=False)
