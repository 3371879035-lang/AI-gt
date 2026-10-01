"""Common-mode expert anchor and differential factor representation.

Only FIT statistics define the Helmert coordinate whitening. The predictive
coding decoder receives a 16-dimensional latent state, never a copy of inputs
or a query target. Its reconstruction energy refines that state, and the Time
head reads the refined state. This changes representation and inference rather
than merely retuning the previous expert-measurement likelihood.
"""
import copy
import numpy as np
import torch
from torch import nn
from common import disjoint
from expert_model import ExpertModel
from residual import wmape

DOMAINS={'family':['factor_product','factor_attention'],'input':['centered','whitened'],'pc':[False,True]}
DEFAULT={'family':'factor_product','input':'centered','pc':False}


def critic(g):
    if set(g)!=set(DOMAINS) or any(g[k] not in v for k,v in DOMAINS.items()):raise ValueError('Undeclared factor-state instruction')


def helmert_basis(n=9):
    h=np.zeros((n,n-1))
    for k in range(1,n):
        h[:k,k-1]=1/np.sqrt(k*(k+1));h[k,k-1]=-k/np.sqrt(k*(k+1))
    return h


def split_experts(p,parts):
    bank=np.c_[p,parts]
    return bank.mean(1),bank@helmert_basis(bank.shape[1])


class FactorNet(nn.Module):
    def __init__(self,g,d=32):
        super().__init__();self.g=dict(g)
        self.main=nn.Sequential(nn.Linear(d,32),nn.GELU(),nn.Linear(32,16))
        if g['family']=='factor_attention':
            self.token=nn.Linear(1,16);self.field=nn.Parameter(torch.randn(d,16)*.02)
            self.attention=nn.TransformerEncoderLayer(16,2,32,dropout=0.,batch_first=True,norm_first=True)
            self.pool=nn.Linear(16,16)
        else:self.left=nn.Linear(d,16);self.right=nn.Linear(d,16)
        self.head=nn.Linear(16,1);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
        if g['pc']:self.decoder=nn.Sequential(nn.Linear(16,32),nn.Tanh(),nn.Linear(32,d))

    def encode(self,x):
        h=self.main(x)
        if self.g['family']=='factor_attention':h=h+self.pool(self.attention(self.token(x[...,None])+self.field[None]).mean(1))
        else:h=h+torch.tanh(self.left(x))*torch.sigmoid(self.right(x))
        return h

    def energy(self,state,prior,observed):
        return .5*(state-prior).square().mean(1)+.05*(self.decoder(state)-observed).square().mean(1)

    def infer(self,x,training=False,encoder_input=None):
        h=self.encode(x if encoder_input is None else encoder_input);direct=self.head(h)[:,0]
        if not self.g['pc']:return direct,h,direct,h
        if not training:h=h.detach();direct=direct.detach()
        state=h
        if not state.requires_grad:state=state.detach().requires_grad_(True)
        for _ in range(3):
            gradient=torch.autograd.grad(self.energy(state,h,x).sum(),state,create_graph=training)[0]
            state=state-.5*gradient
        return self.head(state)[:,0],h,direct,state


class FactorModel(ExpertModel):
    def __init__(self,g,d,seed):
        critic(g)
        super().__init__({'family':'expert_gate','head':'mixture','supervision':'absolute','pc':False},d,seed)
        self.graph=dict(g);self.ids=np.asarray(d['fit_ids']).copy()
        x,y,p,parts,ids,sizes=self.training;anchor,relative=split_experts(p,parts)
        self.relative_center=relative.mean(0);cov=np.cov(relative,rowvar=False,bias=True)
        values,vectors=np.linalg.eigh(cov);floor=max(float(np.trace(cov)/8)*.01,1e-6)
        self.whitener=(vectors*(np.maximum(values,0)+floor)**-.5)@vectors.T
        raw=self.factor_features(x,p,parts,sizes);self.factor_center=raw.mean(0);self.factor_scale=np.maximum(raw.std(0),1e-5)
        self.error_scale=max(float((y-anchor).std()),.1)
        self.tx=torch.tensor(self.factor_normalized(x,p,parts,sizes),dtype=torch.float32)
        self.ty=torch.tensor((y-anchor)/self.error_scale,dtype=torch.float32)
        self.anchor_delta=torch.tensor((anchor-p)/self.error_scale,dtype=torch.float32)
        torch.manual_seed(seed);self.net=FactorNet(g,raw.shape[1])

    def factor_features(self,x,p,parts,sizes):
        anchor,relative=split_experts(p,parts);relative=relative-self.relative_center
        if self.graph['input']=='whitened':relative=relative@self.whitener
        return np.c_[x,anchor,np.log(self.total_fit/np.broadcast_to(sizes,len(x))),relative]

    def factor_normalized(self,x,p,parts,sizes):
        return np.clip((self.factor_features(x,p,parts,sizes)-self.factor_center)/self.factor_scale,-8,8)

    def correction(self,x,p,parts,sizes=None):
        a=self.factor_normalized(x,p,parts,self.total_fit if sizes is None else sizes)
        self.net.eval()
        with torch.enable_grad():residual=self.net.infer(torch.tensor(a,dtype=torch.float32),False)[0].detach().numpy()*self.error_scale
        return split_experts(p,parts)[0]-p+residual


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
    m=FactorModel(g,{k:v for k,v in d.items() if k.startswith(('fit_','aug_'))},seed)
    q,qy,qp,parts,ids=[d['query_'+k] for k in ('x','y','parent','parts','ids')]
    disjoint(m.ids,ids);best=wmape(qy,qp);control=wmape(qy,d['reference_prediction']);chosen=0;mix=0.;state=None
    curves=[{'step':0,'selection_wmape':best,'mix':0.,'parent_control':True}]
    def check(step):
        nonlocal best,chosen,mix,state
        correction=m.correction(q,qp,parts);scores=[(a,wmape(qy,np.maximum(qp+a*correction,1e-6))) for a in (0.,.25,.5,1.)]
        alpha,value=min(scores,key=lambda t:t[1]);nza,nz=min(scores[1:],key=lambda t:t[1]);m.net.eval()
        with torch.enable_grad():out,h,direct,z=m.net.infer(m.tx,False)
        reconstruction=float((m.net.decoder(z)-m.tx).square().mean().detach()) if m.graph['pc'] else None
        curves.append({'step':step,'selection_wmape':value,'mix':alpha,'best_nonzero_wmape':nz,'best_nonzero_mix':nza,
            'training_common_error_mae':float((out-m.ty).abs().mean().detach()*m.error_scale),
            'training_latent_PC_step_norm':float((z-h).square().mean().sqrt().detach()),
            'training_reconstruction_mse':reconstruction,'training_diagnostic_not_neural_OOF':True})
        if value<best-1e-7:best=value;chosen=step;mix=alpha;state=copy.deepcopy(m.net.state_dict())
    optimize(m,steps,check,seed)
    if state is not None:m.net.load_state_dict(state)
    m.mix=mix;pred=m.predict(q,qp,parts,ids);nz=min(c['best_nonzero_wmape'] for c in curves if not c.get('parent_control'))
    return m,{'selected_steps':chosen,'mix':mix,'curves':curves,'search_wmape':wmape(qy,pred),'parent_wmape':wmape(qy,qp),
        'matched_stronger_local_history_wmape':control,'score_delta_vs_same_nested_T2':50*(wmape(qy,qp)-wmape(qy,pred)),
        'score_delta_vs_same_inner_stronger_history':50*(control-wmape(qy,pred)),
        'nonzero_delta_vs_same_nested_T2':50*(wmape(qy,qp)-nz),'nonzero_delta_vs_same_inner_stronger_history':50*(control-nz),
        'reward_reference_is_stronger_of_actual_histories':True,'common_anchor_and_whitening_only_FIT_statistics':True,
        'latent_decoder_has_no_direct_observed_input':True,'query_labels_in_training':False,'query_labels_in_inference':False}
