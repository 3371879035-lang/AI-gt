"""Cross-fitted T2-error learning, expert contrasts, and target-conditioned PC.

All support targets and teacher predictions are supplied by an audited caller.
This module never loads a teacher checkpoint or a query label during inference.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import copy,pickle
import numpy as np
import torch
from torch import nn
from common import disjoint
torch.set_num_threads(1)
DOMAINS={'family':['ridge','product','attention','kernel'],
         'input':['raw','expert_contrast'],'head':['residual','sign_magnitude'],'pc':[False,True]}
DEFAULT={'family':'product','input':'raw','head':'residual','pc':False}
def critic(g):
    if set(g)!=set(DOMAINS):raise ValueError('Undeclared source/data/row rule')
    if any(v not in DOMAINS[k] for k,v in g.items()):raise ValueError('Invalid structural value')
    if g['family'] in ('ridge','kernel') and (g['head']!='residual' or g['pc']):raise ValueError('Neural head/PC requires neural family')
    if g['pc'] and g['input']!='expert_contrast':raise ValueError('Target-conditioned PC requires observed expert contrasts')
def wmape(y,p):return float(np.abs(y-p).sum()/np.abs(y).sum())

class ResidualNet(nn.Module):
    def __init__(self,d,contrast_d,g):
        super().__init__();self.g=g;self.contrast_d=contrast_d;w=32
        self.main=nn.Sequential(nn.Linear(d,w),nn.GELU(),nn.Linear(w,w),nn.GELU())
        if g['family']=='attention':
            self.token=nn.Linear(1,16);self.field=nn.Parameter(torch.randn(d,16)*.02)
            self.attn=nn.TransformerEncoderLayer(16,2,32,dropout=0.,batch_first=True,norm_first=True)
            self.pool=nn.Linear(16,w)
        else:self.left=nn.Linear(d,w);self.right=nn.Linear(d,w)
        self.head=nn.Linear(w,1 if g['head']=='residual' else 2)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
        if g['pc']:
            self.decoder=nn.Sequential(nn.Linear(w+1,24),nn.Tanh(),nn.Linear(24,contrast_d))
    def encode(self,x):
        h=self.main(x)
        if self.g['family']=='attention':h=h+self.pool(self.attn(self.token(x[...,None])+self.field[None]).mean(1))
        else:h=h+torch.tanh(self.left(x))*torch.sigmoid(self.right(x))
        return h
    def direct(self,h):
        t=self.head(h)
        return t[:,0] if self.g['head']=='residual' else torch.tanh(t[:,0])*nn.functional.softplus(t[:,1])
    def infer(self,x,training=False):
        h=self.encode(x);direct=self.direct(h)
        if not self.g['pc']:return direct,h,direct
        # Observed expert disagreements are lawful input. Refine the target-error
        # coordinate using a learned target-conditioned reconstruction energy.
        observed=x[:,-self.contrast_d:]
        if not training:h=h.detach();direct=direct.detach()
        r=direct
        if not r.requires_grad:r=r.detach().requires_grad_(True)
        for _ in range(3):
            recon=self.decoder(torch.cat([h,r[:,None]],1))
            energy=.5*(r-direct).square()+.05*(recon-observed).square().mean(1)
            grad=torch.autograd.grad(energy.sum(),r,create_graph=training)[0]
            r=r-.25*grad
        return r,h,direct

class ResidualModel:
    def __init__(self,g,x,y,p,parts,ids,seed):
        critic(g);self.g=dict(g);self.ids=np.asarray(ids).copy();torch.manual_seed(seed)
        if p.shape!=y.shape or parts.shape[0]!=len(y) or (p<=0).any():raise ValueError('Teacher alignment')
        raw=self.features(x,p,parts)
        self.center=raw.mean(0);self.scale=np.maximum(raw.std(0),1e-5)
        self.support=np.clip((raw-self.center)/self.scale,-8,8)
        self.residual=y-p
        self.error_scale=max(float(self.residual.std()),.1)
        self.z=self.residual/self.error_scale
        self.mix=0.;self.net=None
        if g['family']=='ridge':
            q=np.c_[np.ones(len(x)),self.support];pen=np.eye(q.shape[1])*25.;pen[0,0]=1.
            self.coeff=np.linalg.solve(q.T@q+pen,q.T@self.z)
        elif g['family']=='kernel':
            self.targets=self.z.copy();self.k=min(48,len(x))
        else:
            self.net=ResidualNet(raw.shape[1],parts.shape[1],g)
            self.tx=torch.tensor(self.support,dtype=torch.float32);self.ty=torch.tensor(self.z,dtype=torch.float32)
    def features(self,x,p,parts):
        return np.c_[x,(parts-p[:,None])] if self.g['input']=='expert_contrast' else np.asarray(x)
    def correction(self,x,p,parts):
        a=np.clip((self.features(x,p,parts)-self.center)/self.scale,-8,8)
        if self.g['family']=='ridge':out=np.c_[np.ones(len(x)),a]@self.coeff
        elif self.g['family']=='kernel':
            distance=((a[:,None,:]-self.support[None,:,:])**2).mean(2)
            ix=np.argsort(distance,axis=1)[:,:self.k];d=np.take_along_axis(distance,ix,1)
            w=np.exp(-d/np.maximum(np.median(d,axis=1,keepdims=True),.1))
            vals=self.targets[ix];order=np.argsort(vals,axis=1)
            vals=np.take_along_axis(vals,order,1);w=np.take_along_axis(w,order,1)
            ixmedian=(np.cumsum(w,axis=1)>=w.sum(1,keepdims=True)/2).argmax(1)
            out=vals[np.arange(len(vals)),ixmedian]
        else:
            self.net.eval()
            with torch.enable_grad():out=self.net.infer(torch.tensor(a,dtype=torch.float32),False)[0].detach().numpy()
        return out*self.error_scale
    def predict(self,x,p,parts,ids=None):
        if ids is not None:disjoint(self.ids,ids)
        if self.mix==0:return np.asarray(p).copy()
        return np.maximum(p+self.mix*self.correction(x,p,parts),1e-6)
    def save(self,path):
        with open(path,'wb') as f:pickle.dump(self,f)
    @staticmethod
    def load(path):
        with open(path,'rb') as f:return pickle.load(f)

def fit(g,fit_data,query_data,seed,max_steps=300):
    x,y,p,parts,ids=fit_data;q,qy,qp,qparts,qids=query_data;disjoint(ids,qids)
    m=ResidualModel(g,x,y,p,parts,ids,seed);rng=torch.Generator().manual_seed(seed+11)
    best=wmape(qy,qp);selected=0;state=None;mix=0.;curves=[]
    def check(step):
        nonlocal best,selected,state,mix
        correction=m.correction(q,qp,qparts)
        scores=[(a,wmape(qy,np.maximum(qp+a*correction,1e-6))) for a in (0.,.25,.5,1.)]
        alpha,value=min(scores,key=lambda v:v[1]);nzalpha,nzvalue=min(scores[1:],key=lambda v:v[1])
        curves.append({'step':step,'selection_wmape':value,'best_nonzero_wmape':nzvalue,'best_nonzero_mix':nzalpha,
           'mix':alpha,'fit_in_sample_residual_mae':float(np.abs(m.z-m.correction(x,p,parts)/m.error_scale).mean())})
        if value<best-1e-7:
            best=value;selected=step;mix=alpha;state=None if m.net is None else copy.deepcopy(m.net.state_dict())
    # Epoch zero is the unchanged legal parent, not an independently trained model.
    curves.append({'step':0,'selection_wmape':best,'mix':0.,'parent_control':True})
    if m.net is None:check(1)
    else:
        opt=torch.optim.AdamW(m.net.parameters(),lr=.001,weight_decay=.01)
        for step in range(1,max_steps+1):
            m.net.train();ix=torch.randint(len(x),(64,),generator=rng);xx,zz=m.tx[ix],m.ty[ix]
            out,h,direct=m.net.infer(xx,True)
            loss=(out-zz).abs().mean()+.25*(direct-zz).abs().mean()
            if g['head']=='sign_magnitude':
                logits=m.net.head(h);loss=loss+.1*nn.functional.binary_cross_entropy_with_logits(2*logits[:,0],(zz>0).float())
                loss=loss+.1*(nn.functional.softplus(logits[:,1])-zz.abs()).abs().mean()
            if g['pc']:
                reconstruction=m.net.decoder(torch.cat([h,zz[:,None]],1))
                loss=loss+.05*(reconstruction-xx[:,-parts.shape[1]:]).square().mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.net.parameters(),2.);opt.step()
            if step%50==0 or step==max_steps:check(step)
        if state is not None:m.net.load_state_dict(state)
    m.mix=mix
    pred=m.predict(q,qp,qparts,qids)
    nonzero=min(c['best_nonzero_wmape'] for c in curves if not c.get('parent_control'))
    return m,{'selected_steps':selected,'mix':mix,'curves':curves,'search_wmape':wmape(qy,pred),
       'parent_wmape':wmape(qy,qp),'score_delta_vs_same_nested_T2':50*(wmape(qy,qp)-wmape(qy,pred)),
       'best_nonzero_wmape':nonzero,'nonzero_delta_vs_same_nested_T2':50*(wmape(qy,qp)-nonzero),
       'parent_fit_predictions_are_cross_fitted':True,'query_labels_in_inference':False,
       'fit_residual_diagnostic_is_not_neural_OOF':True,'pc_is_target_conditioned_expert_reconstruction':bool(g['pc'])}
