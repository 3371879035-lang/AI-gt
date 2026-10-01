"""New typed-expert origin: conditional expert mixtures and FIT-only ranking.

The expert bank contains only audited row-excluding official-data teacher outputs.
Unlike a generic residual head, the primary output is a convex expert mixture;
an optional bias is separately declared. Expert ranking supervision never uses
selection/query labels. Selection remains outside the trained model object.
"""
import copy,pickle
import numpy as np
import torch
from torch import nn
from common import disjoint
from residual import wmape

DOMAINS={'family':['expert_gate','expert_attention'],'head':['mixture','bias_mixture'],
         'supervision':['absolute','relative_rank'],'pc':[False,True]}
DEFAULT={'family':'expert_gate','head':'mixture','supervision':'absolute','pc':True}

def critic(g):
    if set(g)!=set(DOMAINS) or any(g[k] not in v for k,v in DOMAINS.items()):raise ValueError('Undeclared expert instruction')

class BankNet(nn.Module):
    def __init__(self,g,center,scale,error_scale):
        super().__init__();self.g=dict(g)
        self.context=nn.Sequential(nn.Linear(24,32),nn.GELU(),nn.Linear(32,32),nn.GELU())
        self.gate=nn.Linear(32,8);nn.init.zeros_(self.gate.weight);nn.init.zeros_(self.gate.bias)
        if g['family']=='expert_attention':
            self.token=nn.Linear(1,16);self.role=nn.Parameter(torch.randn(8,16)*.02)
            self.condition=nn.Linear(32,16)
            self.attention=nn.TransformerEncoderLayer(16,2,32,dropout=0.,batch_first=True,norm_first=True)
            self.token_score=nn.Linear(16,1);nn.init.zeros_(self.token_score.weight);nn.init.zeros_(self.token_score.bias)
            self.context_pool=nn.Linear(16,32)
        else:self.contrast=nn.Sequential(nn.Linear(8,32),nn.Tanh())
        if g['head']=='bias_mixture':
            self.bias=nn.Linear(32,1);nn.init.zeros_(self.bias.weight);nn.init.zeros_(self.bias.bias)
        if g['pc']:self.decoder=nn.Sequential(nn.Linear(33,24),nn.Tanh(),nn.Linear(24,8))
        self.register_buffer('bank_center',torch.tensor(center[-8:]/error_scale,dtype=torch.float32))
        self.register_buffer('bank_scale',torch.tensor(scale[-8:]/error_scale,dtype=torch.float32))
    def bank(self,x):return x[:,-8:]*self.bank_scale+self.bank_center
    def infer(self,x,training=False):
        h=self.context(x[:,:24])
        if self.g['family']=='expert_attention':
            tokens=self.token(x[:,-8:,None])+self.role[None]+self.condition(h)[:,None,:]
            tokens=self.attention(tokens);h=h+self.context_pool(tokens.mean(1))
            logits=self.gate(h)+self.token_score(tokens).squeeze(-1)
        else:
            h=h+self.contrast(x[:,-8:]);logits=self.gate(h)
        weights=logits.softmax(1);direct=(weights*self.bank(x)).sum(1)
        if self.g['head']=='bias_mixture':direct=direct+self.bias(h)[:,0]
        if not self.g['pc']:return direct,h,direct,weights
        if not training:h=h.detach();direct=direct.detach()
        r=direct
        if not r.requires_grad:r=r.detach().requires_grad_(True)
        for _ in range(3):
            recon=self.decoder(torch.cat([h,r[:,None]],1));energy=.5*(r-direct).square()+.05*(recon-x[:,-8:]).square().mean(1)
            grad=torch.autograd.grad(energy.sum(),r,create_graph=training)[0];r=r-.25*grad
        return r,h,direct,weights

class ExpertModel:
    def __init__(self,g,d,seed):
        critic(g);self.graph=dict(g);torch.manual_seed(seed)
        self.ids=np.asarray(d['fit_ids']).copy();self.total_fit=len(self.ids);n=self.total_fit
        if len(d['aug_ids'])!=3*n:raise ValueError('Three paired views required')
        for k in range(3):
            sl=slice(k*n,(k+1)*n)
            for name in ('ids','x','y'):
                if not np.array_equal(d['aug_'+name][sl],d['fit_'+name]):raise ValueError('Paired views not aligned')
        self.training=tuple(d['aug_'+k].copy() for k in ('x','y','parent','parts','ids','sizes'))
        x,y,p,parts,ids,sizes=self.training
        if not np.isfinite(parts).all() or not np.isfinite(p).all() or (sizes<=0).any() or (sizes>=n).any():raise ValueError('Invalid OOF teacher size/value')
        raw=self.features(x,p,parts,sizes);self.center=raw.mean(0);self.scale=np.maximum(raw.std(0),1e-5)
        self.error_scale=max(float((y-p).std()),.1);self.tx=torch.tensor(self.normalized(x,p,parts,sizes),dtype=torch.float32)
        self.ty=torch.tensor((y-p)/self.error_scale,dtype=torch.float32);self.mix=0.
        self.net=BankNet(g,self.center,self.scale,self.error_scale)
    def features(self,x,p,parts,sizes):
        sizes=np.broadcast_to(sizes,len(x))
        return np.c_[x,p,np.log(self.total_fit/sizes),parts-p[:,None]]
    def normalized(self,x,p,parts,sizes):
        # Keep expert values exact; clamping them would turn a convex mixture
        # into a mixture of fabricated clipped expert predictions.
        a=(self.features(x,p,parts,sizes)-self.center)/self.scale
        a[:,:24]=np.clip(a[:,:24],-8,8);return a
    def correction(self,x,p,parts,sizes=None):
        a=self.normalized(x,p,parts,self.total_fit if sizes is None else sizes);self.net.eval()
        with torch.enable_grad():return self.net.infer(torch.tensor(a,dtype=torch.float32),False)[0].detach().numpy()*self.error_scale
    def predict(self,x,p,parts,ids):
        disjoint(self.ids,ids)
        if self.mix==0:return np.asarray(p).copy()
        return np.maximum(p+self.mix*self.correction(x,p,parts),1e-6)
    def save(self,path):
        with open(path,'wb') as f:pickle.dump(self,f)
    @staticmethod
    def load(path):
        with open(path,'rb') as f:return pickle.load(f)

def optimize(m,steps,callback=None,seed=20261001):
    rng=torch.Generator().manual_seed(seed+11);opt=torch.optim.AdamW(m.net.parameters(),lr=.001,weight_decay=.01)
    for step in range(1,steps+1):
        # Paired mean exposure was the useful v2 control; no v2 corrected-time
        # consistency penalty is copied into this independent modeling origin.
        rows=torch.randint(m.total_fit,(64,),generator=rng);ix=torch.cat([rows+k*m.total_fit for k in range(3)])
        xx,zz=m.tx[ix],m.ty[ix];m.net.train();out,h,direct,w=m.net.infer(xx,True)
        loss=(out-zz).abs().mean()+.25*(direct-zz).abs().mean()
        if m.graph['supervision']=='relative_rank':
            # Targets depend only on FIT truth and corresponding lawful teacher
            # predictions; query labels are not arguments to this function.
            expert_error=(m.net.bank(xx)-zz[:,None]).abs().detach()
            targets=(-expert_error).softmax(1)
            loss=loss+.1*(-targets*w.clamp_min(1e-8).log()).sum(1).mean()
        if m.graph['pc']:
            recon=m.net.decoder(torch.cat([h,zz[:,None]],1));loss=loss+.05*(recon-xx[:,-8:]).square().mean()
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.net.parameters(),2.);opt.step()
        if callback and (step%50==0 or step==steps):callback(step)

def fit(g,d,seed,steps=300):
    # Physically exclude even inner selection labels from the model/optimizer.
    fit_only={k:v for k,v in d.items() if k.startswith(('fit_','aug_'))}
    m=ExpertModel(g,fit_only,seed)
    q,qy,qp,parts,ids=[d['query_'+k] for k in ('x','y','parent','parts','ids')]
    disjoint(m.ids,ids);best=wmape(qy,qp);chosen=0;mix=0.;state=None
    control_wmape=wmape(qy,d['control_prediction']);curves=[{'step':0,'selection_wmape':best,'mix':0.,'parent_control':True}]
    def check(step):
        nonlocal best,chosen,mix,state
        correction=m.correction(q,qp,parts);scores=[(a,wmape(qy,np.maximum(qp+a*correction,1e-6))) for a in (0.,.25,.5,1.)]
        a,value=min(scores,key=lambda t:t[1]);nza,nz=min(scores[1:],key=lambda t:t[1]);x,y,p,b,_,sizes=m.training
        train=m.correction(x,p,b,sizes)
        with torch.enable_grad():weights=m.net.infer(m.tx,False)[3].detach().numpy()
        entropy=float((-weights*np.log(np.maximum(weights,1e-8))).sum(1).mean())
        curves.append({'step':step,'selection_wmape':value,'mix':a,'best_nonzero_wmape':nz,'best_nonzero_mix':nza,
            'training_residual_mae':float(np.abs(y-p-train).mean()),'expert_weight_entropy':entropy,
            'paired_corrected_time_disagreement':float(np.abs((p+train).reshape(3,-1)-(p+train).reshape(3,-1).mean(0,keepdims=True)).mean()),
            'training_diagnostic_not_neural_OOF':True})
        if value<best-1e-7:best=value;chosen=step;mix=a;state=copy.deepcopy(m.net.state_dict())
    optimize(m,steps,check,seed)
    if state is not None:m.net.load_state_dict(state)
    m.mix=mix;pred=m.predict(q,qp,parts,ids);nz=min(c['best_nonzero_wmape'] for c in curves if not c.get('parent_control'))
    return m,{'selected_steps':chosen,'mix':mix,'curves':curves,'search_wmape':wmape(qy,pred),'parent_wmape':wmape(qy,qp),
        'matched_Product_paired_mean_wmape':control_wmape,
        'score_delta_vs_same_nested_T2':50*(wmape(qy,qp)-wmape(qy,pred)),
        'score_delta_vs_same_inner_Product_paired_mean':50*(control_wmape-wmape(qy,pred)),
        'nonzero_delta_vs_same_nested_T2':50*(wmape(qy,qp)-nz),
        'nonzero_delta_vs_same_inner_Product_paired_mean':50*(control_wmape-nz),
        'ranking_targets_only_FIT':True,'query_labels_in_training':False,'query_labels_in_inference':False}
