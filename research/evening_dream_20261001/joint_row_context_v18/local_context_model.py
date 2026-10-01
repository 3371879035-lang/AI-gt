"""From-scratch local table-context learning, not external TabPFN inference.

Each FIT episode excludes all episode queries from all support teachers.
New mechanisms are local feature/row attention and a query-specific weighted
posterior, with a direct Time origin that physically masks teacher channels.
Only external inner selection code reads external query labels.
"""
import copy
import numpy as np
import torch
from torch import nn
from common import disjoint
from pair_model import PairModel,DEFAULT as PAIR_DEFAULT,neighbors
from factor_model import FactorNet
from residual import wmape

DOMAINS={'family':['table_product','table_attention','local_posterior'],'target':['residual','time'],'pc':[False,True]}
DEFAULT=dict(family='table_attention',target='time',pc=True)
def critic(g):
    if set(g)!=set(DOMAINS) or any(g[k] not in v for k,v in DOMAINS.items()):raise ValueError('Undeclared local-context graph')

class LocalNet(nn.Module):
    def __init__(self,g):
        super().__init__();self.g=dict(g)
        self.encoder=FactorNet(dict(family='factor_attention' if g['family']=='table_attention' else 'factor_product',pc=g['pc']),32)
        self.qkey=nn.Linear(16,16,bias=False);self.mkey=nn.Linear(16,16,bias=False)
        self.label_value=nn.Linear(1,16,bias=False);self.context_head=nn.Linear(16,1,bias=False)
        nn.init.zeros_(self.context_head.weight)
        self.metric=nn.Parameter(torch.zeros(22));self.posterior_basis=nn.Linear(16,8,bias=False)
    def forward(self,q,s,r,training=False,rng=None):
        n,k,d=s.shape
        qm=q*(torch.rand(q.shape,generator=rng)>.15).float() if training else None
        flat=s.reshape(-1,d);sm=flat*(torch.rand(flat.shape,generator=rng)>.15).float() if training else None
        prior,h,_,z=self.encoder.infer(q,training,qm)
        mp,mh,_,mz=self.encoder.infer(flat,training,sm);mp=mp.reshape(n,k);mz=mz.reshape(n,k,16)
        diff=s[:,:,:22]-q[:,None,:22]
        distance=(diff.square()*self.metric.softmax(0)[None,None,:]).sum(2)
        logits=-distance+(self.qkey(z)[:,None,:]*self.mkey(mz)).sum(2)/4
        w=logits.softmax(1);innovation=r-mp
        if self.g['family']=='local_posterior':
            basis=self.posterior_basis(mz-z[:,None,:]);phi=torch.cat([torch.ones_like(basis[:,:,:1]),basis],2)
            precision=torch.einsum('nk,nki,nkj->nij',w,phi,phi)+torch.diag(torch.tensor([.01]+[.1]*8,device=q.device,dtype=q.dtype))[None]
            rhs=torch.einsum('nk,nki,nk->ni',w,phi,innovation)
            coefficients=torch.linalg.solve(precision,rhs[:,:,None])[:,:,0]
            change=coefficients[:,0]
        else:
            value=mz+self.label_value(innovation[:,:,None]);context=(value*w[:,:,None]).sum(1)
            change=(w*innovation).sum(1)+self.context_head(context)[:,0]
        prediction=prior+change
        rec=((self.encoder.decoder(h)-q).square().mean()+(self.encoder.decoder(mh)-flat).square().mean())/2 if self.g['pc'] else prediction.sum()*0
        movement=(z-h).square().mean().sqrt()
        entropy=-(w*w.clamp_min(1e-8).log()).sum(1).mean()
        return prediction,rec,movement,entropy,change.std(unbiased=False)

class LocalModel(PairModel):
    def __init__(self,g,d,seed):
        critic(g);super().__init__(PAIR_DEFAULT,d,seed);self.graph=dict(g)
        self.time_center=float(np.median(d['fit_y']));self.time_scale=max(float(np.std(d['fit_y'])),.1)
        self.episode_tensors=[]
        for q,mem in self.episodes:
            qa=self.inputs(self.normalized(q[0],q[2],q[3],q[5]));ma=self.inputs(self.normalized(mem[0],mem[2],mem[3],mem[5]))
            ix,_=neighbors(qa,ma,32)
            qr=self.target(q[1],q[2]);mr=self.target(mem[1],mem[2])
            self.episode_tensors.append(tuple(torch.tensor(a,dtype=torch.long if i==4 else torch.float32) for i,a in enumerate((qa,ma,qr,mr,ix))))
        torch.manual_seed(seed);self.net=LocalNet(g);self.feedback=[]
    def inputs(self,x):
        a=np.asarray(x).copy()
        if self.graph['target']=='time':a[:,22:]=0
        return a
    def target(self,y,p):
        return (y-self.time_center)/self.time_scale if self.graph['target']=='time' else (y-p)/self.error_scale
    def correction(self,x,p,parts,sizes=None):
        mem=self.full_memory;self.net.eval()
        q=self.inputs(self.normalized(x,p,parts,self.total_fit if sizes is None else sizes))
        support=self.inputs(self.normalized(mem[0],mem[2],mem[3],mem[5]));ix,_=neighbors(q,support,32)
        r=self.target(mem[1],mem[2]);pieces=[]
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
        out,recon,movement,entropy,change=m.net(q[rows],mem[mi],mr[mi],True,rng)
        mae=(out-qr[rows]).abs().mean();loss=mae+.05*recon if m.graph['pc'] else mae
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.net.parameters(),2.);opt.step()
        m.feedback.append(dict(step=step,training_episode_time_mae=float(mae.detach()*scale),reconstruction_mse=float(recon.detach()),latent_PC_step_norm=float(movement.detach()),context_weight_entropy=float(entropy.detach()),context_innovation_std=float(change.detach())))
        if callback and (step%50==0 or step==steps):callback(step)

def fit(g,d,seed,steps=300):
    training={k:v for k,v in d.items() if k.startswith(('fit_','aug_','e0_','e1_','e2_')) or k=='episode_count'}
    m=LocalModel(g,training,seed);q,qy,qp,parts,ids=[d['query_'+k] for k in ('x','y','parent','parts','ids')];disjoint(m.ids,ids)
    best=wmape(qy,qp);control=wmape(qy,d['reference_prediction']);chosen=0;mix=0.;state=None
    curves=[dict(step=0,selection_wmape=best,mix=0.,parent_control=True)]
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
    return m,dict(selected_steps=chosen,mix=mix,curves=curves,search_wmape=wmape(qy,pred),parent_wmape=wmape(qy,qp),matched_stronger_local_history_wmape=control,score_delta_vs_same_nested_T2=50*(wmape(qy,qp)-wmape(qy,pred)),score_delta_vs_same_inner_stronger_history=50*(control-wmape(qy,pred)),nonzero_delta_vs_same_nested_T2=50*(wmape(qy,qp)-nz),nonzero_delta_vs_same_inner_stronger_history=50*(control-nz),external_query_labels_in_training=False,query_labels_in_inference=False,nested_teacher_queries_excluded=True,external_pretraining_used=False,independent_time_target_excludes_teacher_channels=g['target']=='time')
