"""Official-FIT expert function profiles as lawful table-context coordinates.

Raw view exactly preserves v12. Named-channel view encodes 25 aligned main
and pair log-Time contributions, using FIT-only normalization and nested
support teachers. Direct Time still sees lawful teacher-function effects;
it must not be described as teacher-independent.
"""
import copy
import numpy as np
import torch
from torch import nn
from common import disjoint
from local_context_model import LocalModel,LocalNet,neighbors
from factor_model import FactorNet
from residual import wmape

DOMAINS={'family':['table_product','table_attention'],'target':['residual','time'],'view':['raw','signature']}
DEFAULT=dict(family='table_product',target='residual',view='signature')

def critic(g):
    if set(g)!=set(DOMAINS) or any(g[k] not in v for k,v in DOMAINS.items()):raise ValueError('Undeclared channel-context graph')

class ChannelNet(nn.Module):
    def __init__(self,g,nchannels):
        super().__init__();self.g=dict(g)
        self.encoder=FactorNet(dict(family='factor_attention' if g['family']=='table_attention' else 'factor_product',pc=True),32+nchannels)
        self.qkey=nn.Linear(16,16,bias=False);self.mkey=nn.Linear(16,16,bias=False)
        self.label_value=nn.Linear(1,16,bias=False);self.context_head=nn.Linear(16,1,bias=False)
        nn.init.zeros_(self.context_head.weight)
        self.metric=nn.Parameter(torch.zeros(22));self.channel_metric=nn.Parameter(torch.zeros(nchannels))
    def forward(self,q,s,r,training=False,rng=None):
        n,k,d=s.shape
        qm=q*(torch.rand(q.shape,generator=rng)>.15).float() if training else None
        flat=s.reshape(-1,d);sm=flat*(torch.rand(flat.shape,generator=rng)>.15).float() if training else None
        prior,h,_,z=self.encoder.infer(q,training,qm)
        mp,mh,_,mz=self.encoder.infer(flat,training,sm);mp=mp.reshape(n,k);mz=mz.reshape(n,k,16)
        distance=((s[:,:,:22]-q[:,None,:22]).square()*self.metric.softmax(0)[None,None,:]).sum(2)
        distance=distance+((s[:,:,32:]-q[:,None,32:]).square()*self.channel_metric.softmax(0)[None,None,:]).sum(2)
        logits=-distance+(self.qkey(z)[:,None,:]*self.mkey(mz)).sum(2)/4
        w=logits.softmax(1);innovation=r-mp
        context=((mz+self.label_value(innovation[:,:,None]))*w[:,:,None]).sum(1)
        change=(w*innovation).sum(1)+self.context_head(context)[:,0];prediction=prior+change
        rec=((self.encoder.decoder(h)-q).square().mean()+(self.encoder.decoder(mh)-flat).square().mean())/2
        movement=(z-h).square().mean().sqrt();entropy=-(w*w.clamp_min(1e-8).log()).sum(1).mean()
        return prediction,rec,movement,entropy,change.std(unbiased=False)

def retrieve(q,s,view):
    if view=='raw':return neighbors(q,s,32)[0]
    distance=((q[:,None,:22]-s[None,:,:22])**2).mean(2)+((q[:,None,32:]-s[None,:,32:])**2).mean(2)
    return np.argsort(distance,axis=1)[:,:min(32,len(s))]

class ChannelModel(LocalModel):
    def __init__(self,g,d,seed):
        critic(g);mapped=dict(family=g['family'],target=g['target'],pc=True)
        super().__init__(mapped,d,seed);self.graph=dict(g)
        self.signature_names=np.asarray(d['signature_names']).copy()
        if len(self.signature_names)!=25 or len(set(self.signature_names))!=25:raise ValueError('Invalid semantic coordinates')
        self.full_signature=self.validate_signature(d['fit_signature'],len(self.ids))
        aug=self.validate_signature(d['aug_signature'],len(d['aug_ids']))
        self.signature_center=aug.mean(0);self.signature_scale=np.maximum(aug.std(0),1e-5)
        self.episode_tensors=[]
        for e,(q,mem) in enumerate(self.episodes):
            qs=self.validate_signature(d[f'e{e}_query_signature'],len(q[0]));ms=self.validate_signature(d[f'e{e}_memory_signature'],len(mem[0]))
            qa=self.decorate(self.normalized(q[0],q[2],q[3],q[5]),qs)
            ma=self.decorate(self.normalized(mem[0],mem[2],mem[3],mem[5]),ms)
            ix=retrieve(qa,ma,g['view']);qr=self.target(q[1],q[2]);mr=self.target(mem[1],mem[2])
            self.episode_tensors.append(tuple(torch.tensor(a,dtype=torch.long if i==4 else torch.float32) for i,a in enumerate((qa,ma,qr,mr,ix))))
        torch.manual_seed(seed)
        self.net=LocalNet(mapped) if g['view']=='raw' else ChannelNet(mapped,len(self.signature_names));self.feedback=[]
    def validate_signature(self,a,n):
        a=np.asarray(a)
        if a.shape!=(n,len(self.signature_names)) or not np.isfinite(a).all():raise ValueError('Invalid named-channel alignment')
        return a.copy()
    def decorate(self,x,signature):
        # Only the original teacher-scalar slots are masked by direct Time.
        a=LocalModel.inputs(self,x)
        if self.graph['view']=='raw':return a
        signature=self.validate_signature(signature,len(x))
        return np.c_[a,np.clip((signature-self.signature_center)/self.signature_scale,-8.,8.)]
    def correction(self,x,p,parts,sizes=None,signature=None):
        signature=self.validate_signature(signature,len(x));mem=self.full_memory;self.net.eval()
        q=self.decorate(self.normalized(x,p,parts,self.total_fit if sizes is None else sizes),signature)
        support=self.decorate(self.normalized(mem[0],mem[2],mem[3],mem[5]),self.full_signature)
        ix=retrieve(q,support,self.graph['view']);r=self.target(mem[1],mem[2]);pieces=[]
        for start in range(0,len(q),64):
            sub=ix[start:start+64]
            with torch.enable_grad():out=self.net(torch.tensor(q[start:start+64],dtype=torch.float32),torch.tensor(support[sub],dtype=torch.float32),torch.tensor(r[sub],dtype=torch.float32))[0]
            pieces.append(out.detach().numpy())
        out=np.concatenate(pieces)
        return out*self.time_scale+self.time_center-p if self.graph['target']=='time' else out*self.error_scale
    def predict(self,x,p,parts,ids,signature):
        disjoint(self.ids,ids);self.validate_signature(signature,len(x))
        if self.mix==0:return np.asarray(p).copy()
        return np.maximum(p+self.mix*self.correction(x,p,parts,signature=signature),1e-6)

def optimize(m,steps,callback=None,seed=20261001):
    rng=torch.Generator().manual_seed(seed+11);opt=torch.optim.AdamW(m.net.parameters(),lr=.001,weight_decay=.01)
    scale=m.time_scale if m.graph['target']=='time' else m.error_scale
    for step in range(1,steps+1):
        e=int(torch.randint(3,(1,),generator=rng));q,mem,qr,mr,near=m.episode_tensors[e]
        rows=torch.randint(len(q),(32,),generator=rng);mi=near[rows];m.net.train()
        out,recon,movement,entropy,change=m.net(q[rows],mem[mi],mr[mi],True,rng)
        mae=(out-qr[rows]).abs().mean();loss=mae+.05*recon
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.net.parameters(),2.);opt.step()
        m.feedback.append(dict(step=step,training_episode_time_mae=float(mae.detach()*scale),reconstruction_mse=float(recon.detach()),latent_PC_step_norm=float(movement.detach()),context_weight_entropy=float(entropy.detach()),context_innovation_std=float(change.detach())))
        if callback and (step%50==0 or step==steps):callback(step)

def fit(g,d,seed,steps=300):
    training={k:v for k,v in d.items() if k.startswith(('fit_','aug_','e0_','e1_','e2_')) or k in ('episode_count','signature_names')}
    m=ChannelModel(g,training,seed);q,qy,qp,parts,ids,signature=[d['query_'+k] for k in ('x','y','parent','parts','ids','signature')];disjoint(m.ids,ids)
    best=wmape(qy,qp);control=wmape(qy,d['reference_prediction']);chosen=0;mix=0.;state=None
    curves=[dict(step=0,selection_wmape=best,mix=0.,parent_control=True)]
    def check(step):
        nonlocal best,chosen,mix,state
        c=m.correction(q,qp,parts,signature=signature);scores=[(a,wmape(qy,np.maximum(qp+a*c,1e-6))) for a in (0.,.25,.5,1.)]
        alpha,value=min(scores,key=lambda t:t[1]);nza,nz=min(scores[1:],key=lambda t:t[1]);feedback=m.feedback[-50:]
        diag={k:float(np.mean([f[k] for f in feedback])) for k in feedback[0] if k!='step'}
        curves.append(dict(step=step,selection_wmape=value,mix=alpha,best_nonzero_wmape=nz,best_nonzero_mix=nza,query_correction_std=float(c.std()),training_diagnostic_not_neural_OOF=True,**diag))
        if value<best-1e-7:best=value;chosen=step;mix=alpha;state=copy.deepcopy(m.net.state_dict())
    optimize(m,steps,check,seed)
    if state is not None:m.net.load_state_dict(state)
    m.mix=mix;pred=m.predict(q,qp,parts,ids,signature);nz=min(c['best_nonzero_wmape'] for c in curves if not c.get('parent_control'))
    return m,dict(selected_steps=chosen,mix=mix,curves=curves,search_wmape=wmape(qy,pred),parent_wmape=wmape(qy,qp),matched_stronger_local_history_wmape=control,score_delta_vs_same_nested_T2=50*(wmape(qy,qp)-wmape(qy,pred)),score_delta_vs_same_inner_stronger_history=50*(control-wmape(qy,pred)),nonzero_delta_vs_same_nested_T2=50*(wmape(qy,qp)-nz),nonzero_delta_vs_same_inner_stronger_history=50*(control-nz),external_query_labels_in_training=False,query_labels_in_inference=False,teacher_effect_is_not_query_label=True,external_pretraining_used=False,direct_Time_uses_lawful_teacher_effects=g['target']=='time' and g['view']=='signature')
