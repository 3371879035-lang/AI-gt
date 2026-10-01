"""Jointly learn a feature prior trend and context innovation function.

Each episode's memory contains only FIT residuals from teachers that excluded
all episode queries. A 17-coordinate ridge posterior is solved on that memory;
gradients of query FIT errors teach the latent kernel, rather than regress a
point or learn pair differences. The fixed regularizer is a declared Gaussian
prior. Its variance diagnostic is not a calibrated uncertainty/noise floor.
"""
import copy
import numpy as np
import torch
from common import disjoint
from factor_model import FactorNet
from pair_model import PairModel,DEFAULT as PAIR_DEFAULT
from residual import wmape

DOMAINS={'family':['hierarchical_product','hierarchical_attention'],'prior':['zero','learned'],'pc':[False,True]}
DEFAULT=dict(family='hierarchical_product',prior='learned',pc=True)

def critic(g):
    if set(g)!=set(DOMAINS) or any(g[k] not in v for k,v in DOMAINS.items()):raise ValueError('Undeclared function-posterior graph')

def posterior(q,support,residual):
    phi=torch.cat([torch.ones_like(support[:,:1]),support],1);query=torch.cat([torch.ones_like(q[:,:1]),q],1)
    prior=torch.tensor([.01]+[.1]*support.shape[1],dtype=support.dtype,device=support.device)
    precision=phi.T@phi/len(phi)+torch.diag(prior);rhs=phi.T@residual/len(phi)
    weights=torch.linalg.solve(precision,rhs)
    variance=(query*torch.linalg.solve(precision,query.T).T).sum(1)/len(phi)
    return query@weights,weights,variance

class HierarchicalModel(PairModel):
    def __init__(self,g,d,seed):
        critic(g);super().__init__(PAIR_DEFAULT,d,seed);self.graph=dict(g)
        torch.manual_seed(seed);self.net=FactorNet(dict(family='factor_attention' if g['family']=='hierarchical_attention' else 'factor_product',pc=g['pc']),32)
        self.feedback=[]
    def inputs(self,x):return x
    def decode(self,q,mem,r,training=False,rng=None):
        q,mem=self.inputs(q),self.inputs(mem)
        masked_q=q*(torch.rand(q.shape,generator=rng)>.15).float() if training else None
        masked_m=mem*(torch.rand(mem.shape,generator=rng)>.15).float() if training else None
        direct,h,_,state=self.net.infer(q,training,masked_q)
        mdirect,mh,_,ms=self.net.infer(mem,training,masked_m)
        learned=self.graph['prior']=='learned'
        innovation=r-mdirect if learned else r
        change,weights,var=posterior(state,ms,innovation)
        out=direct+change if learned else change
        rec=(self.net.decoder(h)-q).square().mean()+(self.net.decoder(mh)-mem).square().mean() if self.graph['pc'] else out.sum()*0
        self.last_prior_mae=(direct.detach().abs().mean()) if learned else out.detach().sum()*0
        self.last_innovation_std=innovation.detach().std(unbiased=False)
        self.last_adaptation_std=change.detach().std(unbiased=False)
        return out,rec/2,(state-h).square().mean().sqrt(),var,weights

    def correction(self,x,p,parts,sizes=None):
        mem=self.full_memory;self.net.eval();query=self.normalized(x,p,parts,self.total_fit if sizes is None else sizes)
        support=self.normalized(mem[0],mem[2],mem[3],mem[5]);r=(mem[1]-mem[2])/self.error_scale
        with torch.enable_grad():out=self.decode(torch.tensor(query,dtype=torch.float32),torch.tensor(support,dtype=torch.float32),torch.tensor(r,dtype=torch.float32),False)[0]
        return out.detach().numpy()*self.error_scale

def optimize(m,steps,callback=None,seed=20261001):
    rng=torch.Generator().manual_seed(seed+11);opt=torch.optim.AdamW(m.net.parameters(),lr=.001,weight_decay=.01)
    for step in range(1,steps+1):
        e=int(torch.randint(3,(1,),generator=rng));q,mem,qr,mr,_=m.episode_tensors[e];rows=torch.randint(len(q),(64,),generator=rng)
        m.net.train();out,recon,movement,var,weights=m.decode(q[rows],mem,mr,True,rng);loss=(out-qr[rows]).abs().mean()
        if m.graph['pc']:loss=loss+.05*recon
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.net.parameters(),2.);opt.step()
        m.feedback.append(dict(step=step,training_episode_query_mae=float((out-qr[rows]).abs().mean().detach()*m.error_scale),reconstruction_mse=float(recon.detach()),latent_PC_step_norm=float(movement.detach()),posterior_variance_proxy=float(var.mean().detach()),posterior_weight_norm=float(weights.norm().detach()),learned_prior_output_magnitude=float(m.last_prior_mae),support_innovation_std=float(m.last_innovation_std),context_adaptation_std=float(m.last_adaptation_std)))
        if callback and(step%50==0 or step==steps):callback(step)

def fit(g,d,seed,steps=300):
    training={k:v for k,v in d.items() if k.startswith(('fit_','aug_','e0_','e1_','e2_')) or k=='episode_count'}
    m=HierarchicalModel(g,training,seed);q,qy,qp,parts,ids=[d['query_'+k] for k in ('x','y','parent','parts','ids')];disjoint(m.ids,ids)
    best=wmape(qy,qp);control=wmape(qy,d['reference_prediction']);chosen=0;mix=0.;state=None
    curves=[dict(step=0,selection_wmape=best,mix=0.,parent_control=True)]
    def check(step):
        nonlocal best,chosen,mix,state
        c=m.correction(q,qp,parts);scores=[(a,wmape(qy,np.maximum(qp+a*c,1e-6))) for a in (0.,.25,.5,1.)]
        alpha,value=min(scores,key=lambda t:t[1]);nza,nz=min(scores[1:],key=lambda t:t[1]);feedback=m.feedback[-50:]
        diag={k:float(np.mean([f[k] for f in feedback])) for k in feedback[0] if k!='step'}
        curves.append(dict(step=step,selection_wmape=value,mix=alpha,best_nonzero_wmape=nz,best_nonzero_mix=nza,query_correction_std=float(c.std()),episode_query_diagnostic_is_training_not_neural_OOF=True,**diag))
        if value<best-1e-7:best=value;chosen=step;mix=alpha;state=copy.deepcopy(m.net.state_dict())
    optimize(m,steps,check,seed)
    if state is not None:m.net.load_state_dict(state)
    m.mix=mix;pred=m.predict(q,qp,parts,ids);nz=min(c['best_nonzero_wmape'] for c in curves if not c.get('parent_control'))
    return m,dict(selected_steps=chosen,mix=mix,curves=curves,search_wmape=wmape(qy,pred),parent_wmape=wmape(qy,qp),matched_stronger_local_history_wmape=control,score_delta_vs_same_nested_T2=50*(wmape(qy,qp)-wmape(qy,pred)),score_delta_vs_same_inner_stronger_history=50*(control-wmape(qy,pred)),nonzero_delta_vs_same_nested_T2=50*(wmape(qy,qp)-nz),nonzero_delta_vs_same_inner_stronger_history=50*(control-nz),context_labels_only_training_FIT=True,nested_teacher_queries_excluded=True,external_query_labels_in_training=False,query_labels_in_inference=False,posterior_variance_not_calibrated=True,both_priors_have_same_FIT_support_and_query_label_exposure=True)
