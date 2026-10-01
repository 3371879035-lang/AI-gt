"""Paired teacher supervision and explicit finite-sample error decomposition.

All three teacher variants for a FIT row exclude that row from teacher fitting.
The query uses its real full-FIT teacher size, never a query target.
"""
import copy
import numpy as np
import torch
from torch import nn
from adapter import Adapter
from residual import ResidualNet,wmape
from common import disjoint

DOMAINS={'family':['product','attention'],'input':['contrast','teacher_level'],
         'head':['residual','sign_magnitude','finite_size'],
         'supervision':['independent','paired_mean','paired_consistency','paired_robust'],'pc':[False,True]}
DEFAULT={'family':'product','input':'contrast','head':'residual','supervision':'independent','pc':True}

def critic(g):
    if set(g)!=set(DOMAINS) or any(v not in DOMAINS[k] for k,v in g.items()):raise ValueError('Undeclared data/structure instruction')

class FiniteNet(ResidualNet):
    def __init__(self,d,c,g):
        super().__init__(d,c,g);self.head=nn.Linear(32,2);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
    def direct(self,h):
        ab=self.head(h)
        # Full-FIT query -> coordinate zero. Estimate the large-FIT intercept
        # separately from a finite-size component rather than extrapolating an
        # arbitrary nonlinear size feature. No convergence law is assumed true.
        return ab[:,0]+ab[:,1]*self.inverse_size

class PairedModel(Adapter):
    def __init__(self,g,d,seed):
        critic(g);self.hypothesis=dict(g)
        n=len(d['fit_ids'])
        if len(d['aug_ids'])!=3*n or any(not np.array_equal(d['aug_ids'][k*n:(k+1)*n],d['fit_ids']) for k in range(3)):
            raise ValueError('Paired teacher row identities differ')
        if any(not np.array_equal(d['aug_y'][k*n:(k+1)*n],d['fit_y']) for k in range(3)):raise ValueError('Paired labels differ')
        if any(not np.array_equal(d['aug_x'][k*n:(k+1)*n],d['fit_x']) for k in range(3)):raise ValueError('Paired raw inputs differ')
        base={'family':g['family'],'input':'expert_contrast','head':'residual' if g['head']=='finite_size' else g['head'],
              'pc':g['pc'],'curriculum':'multi_fit'}
        super().__init__(base,d,seed)
        self.pair_rows=n
        if g['head']=='finite_size':self.net=FiniteNet(self.support.shape[1],8,self.g)
    def features(self,x,p,parts):
        if self.hypothesis['input']=='teacher_level':return np.c_[x,p,parts-p[:,None]]
        return np.c_[x,parts-p[:,None]]
    def size_coordinate(self,sizes,n):
        return torch.tensor(self.total_fit/np.broadcast_to(sizes,n)-1.,dtype=torch.float32)
    def correction(self,x,p,parts,sizes=None,memory=None):
        if self.hypothesis['head']=='finite_size':self.net.inverse_size=self.size_coordinate(self.total_fit if sizes is None else sizes,len(x))
        return super().correction(x,p,parts,sizes,memory)
    def draw(self,rng):
        if self.hypothesis['supervision']=='independent':ix=torch.randint(len(self.tx),(64,),generator=rng)
        else:
            rows=torch.randint(self.pair_rows,(64,),generator=rng)
            ix=torch.cat([rows+k*self.pair_rows for k in range(3)])
        if self.hypothesis['head']=='finite_size':self.net.inverse_size=self.size_coordinate(self.teacher_sizes[ix.numpy()],len(ix))
        return self.tx[ix],self.ty[ix],ix

def optimize(m,steps,callback=None,seed=20261001):
    rng=torch.Generator().manual_seed(seed+11);opt=torch.optim.AdamW(m.net.parameters(),lr=.001,weight_decay=.01)
    for step in range(1,steps+1):
        m.net.train();xx,zz,ix=m.draw(rng);out,h,direct=m.net.infer(xx,True)
        errors=(out-zz).abs()
        loss=errors.mean()+.25*(direct-zz).abs().mean()
        supervision=m.hypothesis['supervision']
        if supervision=='paired_robust':loss=errors.reshape(3,-1).mean(1).max()+.25*(direct-zz).abs().mean()
        elif supervision=='paired_consistency':
            p=torch.tensor(m.training_data[2][ix.numpy()],dtype=torch.float32)
            corrected=(p/m.error_scale+out).reshape(3,-1)
            loss=loss+.25*(corrected-corrected.mean(0,keepdim=True)).abs().mean()
        if m.hypothesis['head']=='sign_magnitude':
            logits=m.net.head(h);loss=loss+.1*nn.functional.binary_cross_entropy_with_logits(2*logits[:,0],(zz>0).float())
            loss=loss+.1*(nn.functional.softplus(logits[:,1])-zz.abs()).abs().mean()
        if m.hypothesis['pc']:
            recon=m.net.decoder(torch.cat([h,zz[:,None]],1));loss=loss+.05*(recon-xx[:,-8:]).square().mean()
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.net.parameters(),2.);opt.step()
        if callback and (step%50==0 or step==steps):callback(step)

def fit(g,d,seed,steps=300):
    m=PairedModel(g,d,seed);q,qy,qp,b,ids=[d['query_'+k] for k in ('x','y','parent','parts','ids')]
    disjoint(m.ids,ids);best=wmape(qy,qp);chosen=0;mix=0.;state=None;curves=[{'step':0,'selection_wmape':best,'mix':0.,'parent_control':True}]
    def check(step):
        nonlocal best,chosen,mix,state
        correction=m.correction(q,qp,b);scores=[(a,wmape(qy,np.maximum(qp+a*correction,1e-6))) for a in (0.,.25,.5,1.)]
        alpha,value=min(scores,key=lambda s:s[1]);nzalpha,nzvalue=min(scores[1:],key=lambda s:s[1])
        x,y,p,parts,_=m.training_data;train=m.correction(x,p,parts,m.teacher_sizes)
        agreement=float(np.abs((p+train).reshape(3,-1)-(p+train).reshape(3,-1).mean(0,keepdims=True)).mean())
        curves.append({'step':step,'selection_wmape':value,'mix':alpha,'best_nonzero_wmape':nzvalue,'best_nonzero_mix':nzalpha,
                       'training_residual_mae':float(np.abs(y-p-train).mean()),'paired_corrected_time_disagreement':agreement,
                       'training_diagnostic_not_neural_OOF':True})
        if value<best-1e-7:best=value;chosen=step;mix=alpha;state=copy.deepcopy(m.net.state_dict())
    optimize(m,steps,check,seed)
    if state is not None:m.net.load_state_dict(state)
    m.mix=mix;pred=m.predict(q,qp,b,ids);nz=min(c['best_nonzero_wmape'] for c in curves if not c.get('parent_control'))
    return m,{'selected_steps':chosen,'mix':mix,'curves':curves,'search_wmape':wmape(qy,pred),'parent_wmape':wmape(qy,qp),
             'score_delta_vs_same_nested_T2':50*(wmape(qy,qp)-wmape(qy,pred)),
             'nonzero_delta_vs_same_nested_T2':50*(wmape(qy,qp)-nz),
             'query_labels_in_inference':False,'three_official_teacher_views_per_FIT_row':True,
             'paired_mean_is_sampling_control_not_independent_structure':g['supervision']=='paired_mean'}
