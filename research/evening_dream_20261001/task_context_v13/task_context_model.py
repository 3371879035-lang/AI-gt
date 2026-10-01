"""Official-FIT feature-completion episodes teach the context operator.

Target feature is absent from query AND support features, support labels belong
only to FIT. No generated external task or pretrained checkpoint is used.
Pretraining adds 100 updates, disclosed rather than claimed equal compute.
"""
import copy
import numpy as np
import torch
from torch import nn
from common import disjoint
from local_context_model import LocalModel,LocalNet,neighbors
from residual import wmape

DOMAINS={'family':['table_product','table_attention'],'target':['residual','time'],'schedule':['none','joint','pretrain']}
DEFAULT=dict(family='table_attention',target='time',schedule='joint')
def critic(g):
    if set(g)!=set(DOMAINS) or any(g[k] not in v for k,v in DOMAINS.items()):raise ValueError('Undeclared task-context graph')

class TaskNet(LocalNet):
    def __init__(self,g):
        super().__init__(g);self.task_embedding=nn.Embedding(22,16);self.task_projection=nn.Linear(16,32,bias=False)
    def forward(self,q,s,r,training=False,rng=None,task=None):
        if task is None:return super().forward(q,s,r,training,rng)
        descriptor=self.task_projection(self.task_embedding(torch.tensor(task,device=q.device)))
        return super().forward(q+descriptor[None],s+descriptor[None,None],r,training,rng)

class TaskModel(LocalModel):
    def __init__(self,g,d,seed):
        critic(g);mapped=dict(family=g['family'],target=g['target'],pc=True)
        super().__init__(mapped,d,seed);self.graph=dict(g)
        torch.manual_seed(seed);self.net=TaskNet(mapped);self.feedback=[]
    def feature_episode(self,e,field,rows):
        q,s,_,_,_=self.episode_tensors[e]
        # Original raw FIT feature normalization uses only FIT statistics.
        q=q.clone();s=s.clone();qr=q[rows,field].clone();sr=s[:,field].clone()
        q[:,field]=0.;s[:,field]=0.;q[:,22:]=0.;s[:,22:]=0.
        # Retrieval uses only masked known fields, never held target values.
        ix,_=neighbors(q[rows].numpy(),s.numpy(),32);ix=torch.tensor(ix,dtype=torch.long)
        return q[rows],s[ix],qr,sr[ix]

def optimize(m,steps,callback=None,seed=20261001):
    rng=torch.Generator().manual_seed(seed+11);opt=torch.optim.AdamW(m.net.parameters(),lr=.001,weight_decay=.01)
    warm=min(steps,100) if m.graph['schedule']=='pretrain' else 0
    scale=m.time_scale if m.graph['target']=='time' else m.error_scale
    for step in range(1,steps+1):
        e=int(torch.randint(3,(1,),generator=rng));q,s,qr,sr,near=m.episode_tensors[e]
        rows=torch.randint(len(q),(32,),generator=rng);mi=near[rows];m.net.train()
        out,recon,movement,entropy,change=m.net(q[rows],s[mi],sr[mi],True,rng)
        mae=(out-qr[rows]).abs().mean();base=mae+.05*recon;aux=base.detach()*0
        if m.graph['schedule']!='none':
            field=int(torch.randint(22,(1,),generator=rng));aq,am,at,ar=m.feature_episode(e,field,rows)
            ap,arec,*_=m.net(aq,am,ar,True,rng,task=field);aux=(ap-at).abs().mean()+.05*arec
        loss=aux if step<=warm else (base+.2*aux if m.graph['schedule']=='joint' else base)
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.net.parameters(),2.);opt.step()
        m.feedback.append(dict(step=step,training_episode_time_mae=float(mae.detach()*scale),FIT_feature_task_loss=float(aux.detach()),feature_pretraining_phase=step<=warm,reconstruction_mse=float(recon.detach()),latent_PC_step_norm=float(movement.detach()),context_weight_entropy=float(entropy.detach()),context_innovation_std=float(change.detach())))
        if callback and step>warm and(step%50==0 or step==steps):callback(step)

def fit(g,d,seed,steps=300):
    training={k:v for k,v in d.items() if k.startswith(('fit_','aug_','e0_','e1_','e2_')) or k=='episode_count'}
    m=TaskModel(g,training,seed);q,qy,qp,parts,ids=[d['query_'+k] for k in ('x','y','parent','parts','ids')];disjoint(m.ids,ids)
    best=wmape(qy,qp);control=wmape(qy,d['reference_prediction']);chosen=0;mix=0.;state=None
    curves=[dict(step=0,selection_wmape=best,mix=0.,parent_control=True)]
    def check(step):
        nonlocal best,chosen,mix,state
        c=m.correction(q,qp,parts);scores=[(a,wmape(qy,np.maximum(qp+a*c,1e-6))) for a in (0.,.25,.5,1.)]
        alpha,value=min(scores,key=lambda t:t[1]);nza,nz=min(scores[1:],key=lambda t:t[1]);feedback=m.feedback[-50:]
        diag={k:float(np.mean([f[k] for f in feedback])) for k in feedback[0] if k!='step'}
        curves.append(dict(step=step,selection_wmape=value,mix=alpha,best_nonzero_wmape=nz,best_nonzero_mix=nza,query_correction_std=float(c.std()),training_diagnostic_not_neural_OOF=True,**diag))
        if value<best-1e-7:best=value;chosen=step;mix=alpha;state=copy.deepcopy(m.net.state_dict())
    total=steps+100 if g['schedule']=='pretrain' else steps
    optimize(m,total,check,seed)
    if state is not None:m.net.load_state_dict(state)
    m.mix=mix;pred=m.predict(q,qp,parts,ids);nz=min(c['best_nonzero_wmape'] for c in curves if not c.get('parent_control'))
    return m,dict(selected_steps=chosen,mix=mix,curves=curves,search_wmape=wmape(qy,pred),parent_wmape=wmape(qy,qp),matched_stronger_local_history_wmape=control,score_delta_vs_same_nested_T2=50*(wmape(qy,qp)-wmape(qy,pred)),score_delta_vs_same_inner_stronger_history=50*(control-wmape(qy,pred)),nonzero_delta_vs_same_nested_T2=50*(wmape(qy,qp)-nz),nonzero_delta_vs_same_inner_stronger_history=50*(control-nz),external_query_labels_in_training=False,query_labels_in_inference=False,nested_teacher_queries_excluded=True,external_pretraining_used=False,pretraining_extra_updates=100 if g['schedule']=='pretrain' else 0,feature_task_input_masks_target_values=True)
