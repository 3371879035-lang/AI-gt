"""Remove teacher-size nuisance from latent state, retaining a private size head.

Three lawful row-excluding teacher views share official FIT truth. Their view
identity is an auxiliary training domain, not a competition label. Gradient
reversal pressures the shared representation to hide this domain while a
declared size coefficient can explain finite-FIT effects outside the encoder.
The discriminator is absent from prediction. This is not an invariance proof.
"""
import copy
import numpy as np
import torch
from torch import nn
from common import disjoint
from expert_model import ExpertModel
from factor_model import FactorNet
from residual import wmape

DOMAINS={'family':['domain_product','domain_attention'],'adversary':['detached_control','reverse'],
         'head':['shared','conditioned'],'pc':[False,True]}
DEFAULT={'family':'domain_product','adversary':'reverse','head':'conditioned','pc':True}

def critic(g):
    if set(g)!=set(DOMAINS) or any(g[k] not in v for k,v in DOMAINS.items()):raise ValueError('Undeclared nuisance-state graph')

class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x):return x.view_as(x)
    @staticmethod
    def backward(ctx,g):return -g

class DomainNet(FactorNet):
    def __init__(self,g):
        super().__init__(dict(family='factor_attention' if g['family']=='domain_attention' else 'factor_product',pc=g['pc']),31)
        self.graph=dict(g);self.head=nn.Linear(16,2);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
        self.discriminator=nn.Sequential(nn.Linear(16,16),nn.Tanh(),nn.Linear(16,3))
    def outputs(self,x,level,training=False,encoder_input=None):
        _,h,_,state=self.infer(x,training,encoder_input)
        def time(z):
            ab=self.head(z);return ab[:,0]+(ab[:,1]*level if self.graph['head']=='conditioned' else 0.)
        domain_input=Reverse.apply(state) if self.graph['adversary']=='reverse' else state.detach()
        return time(state),time(h),h,state,self.discriminator(domain_input)

class DomainModel(ExpertModel):
    def __init__(self,g,d,seed):
        critic(g);super().__init__(dict(family='expert_gate',head='mixture',supervision='absolute',pc=False),d,seed)
        self.graph=dict(g);self.tx=self.tx[:,[i for i in range(32) if i!=23]]
        self.level=torch.tensor(np.log(self.total_fit/self.training[5]),dtype=torch.float32)
        self.domain=torch.arange(3).repeat_interleave(self.total_fit)
        torch.manual_seed(seed);self.net=DomainNet(g);self.feedback=[]
    def state_inputs(self,x,p,parts,sizes):
        return self.normalized(x,p,parts,sizes)[:,[i for i in range(32) if i!=23]]
    def correction(self,x,p,parts,sizes=None):
        sizes=self.total_fit if sizes is None else sizes;xx=self.state_inputs(x,p,parts,sizes)
        level=np.log(self.total_fit/np.broadcast_to(sizes,len(x)));self.net.eval()
        with torch.enable_grad():out=self.net.outputs(torch.tensor(xx,dtype=torch.float32),torch.tensor(level,dtype=torch.float32),False)[0]
        return out.detach().numpy()*self.error_scale

def optimize(m,steps,callback=None,seed=20261001):
    rng=torch.Generator().manual_seed(seed+11);opt=torch.optim.AdamW(m.net.parameters(),lr=.001,weight_decay=.01)
    for step in range(1,steps+1):
        rows=torch.randint(m.total_fit,(64,),generator=rng);ix=torch.cat([rows+k*m.total_fit for k in range(3)])
        xx,yy=m.tx[ix],m.ty[ix];masked=xx*(torch.rand(xx.shape,generator=rng)>.15).float();m.net.train()
        out,direct,h,state,logits=m.net.outputs(xx,m.level[ix],True,masked)
        target=(out-yy).abs().mean()+.25*(direct-yy).abs().mean();domain_loss=nn.functional.cross_entropy(logits,m.domain[ix])
        rec=(m.net.decoder(h)-xx).square().mean() if m.graph['pc'] else target*0
        loss=target+.1*domain_loss+(.05*rec if m.graph['pc'] else 0.)
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.net.parameters(),2.);opt.step()
        m.feedback.append(dict(step=step,training_residual_mae=float((out-yy).abs().mean().detach()*m.error_scale),domain_cross_entropy=float(domain_loss.detach()),domain_accuracy=float((logits.argmax(1)==m.domain[ix]).float().mean().detach()),latent_PC_step_norm=float((state-h).square().mean().sqrt().detach()),reconstruction_mse=float(rec.detach())))
        if callback and(step%50==0 or step==steps):callback(step)

def fit(g,d,seed,steps=300):
    m=DomainModel(g,{k:v for k,v in d.items() if k.startswith(('fit_','aug_'))},seed)
    q,qy,qp,parts,ids=[d['query_'+k] for k in ('x','y','parent','parts','ids')];disjoint(m.ids,ids)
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
    return m,dict(selected_steps=chosen,mix=mix,curves=curves,search_wmape=wmape(qy,pred),parent_wmape=wmape(qy,qp),matched_stronger_local_history_wmape=control,score_delta_vs_same_nested_T2=50*(wmape(qy,qp)-wmape(qy,pred)),score_delta_vs_same_inner_stronger_history=50*(control-wmape(qy,pred)),nonzero_delta_vs_same_nested_T2=50*(wmape(qy,qp)-nz),nonzero_delta_vs_same_inner_stronger_history=50*(control-nz),domain_labels_only_teacher_view_identity=True,domain_classifier_not_used_for_inference=True,external_query_labels_in_training=False,query_labels_in_inference=False)
