"""Scratch T2 error adaptation with teacher-size supervision and isolated context.

Context episodes contain support-only cross-fitted errors. Every episode query
is absent from every teacher fit used to form that episode's memory.
No query target is passed to prediction or memory construction.
"""
import copy
import numpy as np
import torch
from torch import nn
from residual import ResidualModel,ResidualNet,wmape
from common import disjoint

DOMAINS={'family':['ridge','product','attention','context_attention','context_kernel'],
         'input':['expert_contrast','reliability'],'head':['residual','sign_magnitude'],
         'pc':[False,True],'curriculum':['original','multi_fit']}
DEFAULT={'family':'product','input':'expert_contrast','head':'sign_magnitude','pc':True,'curriculum':'original'}

def critic(g):
    if set(g)!=set(DOMAINS) or any(v not in DOMAINS[k] for k,v in g.items()):raise ValueError('Undeclared structural instruction')
    if g['family'] in ('ridge','context_kernel') and (g['head']!='residual' or g['pc']):raise ValueError('Neural mechanism on non-neural branch')
    if g['family'].startswith('context') and g['curriculum']!='original':raise ValueError('Multi-fit context episodes not constructed')
    if g['input']=='reliability' and g['curriculum']!='multi_fit':raise ValueError('Teacher-size input requires multiple training sizes')

class ContextNet(ResidualNet):
    def __init__(self,d,c,g):
        super().__init__(d,c,g)
        self.memory_key=nn.Linear(d,32)
        self.memory_value=nn.Sequential(nn.Linear(d+1,32),nn.Tanh())
        self.cross=nn.MultiheadAttention(32,4,dropout=0.,batch_first=True)
    def encode(self,x):
        h=super().encode(x)
        keys,errors=self.memory
        k=self.memory_key(keys)[None]
        v=self.memory_value(torch.cat([keys,errors[:,None]],1))[None]
        return h+self.cross(h[None],k,v,need_weights=False)[0][0]

class Adapter(ResidualModel):
    def __init__(self,g,data,seed):
        critic(g);self.struct=dict(g);self.total_fit=len(data['fit_ids'])
        prefix='aug' if g['curriculum']=='multi_fit' else 'fit'
        self.teacher_sizes=np.asarray(data[prefix+'_sizes'])
        self.current_sizes=self.teacher_sizes
        self.training_data=tuple(data[prefix+'_'+k] for k in ('x','y','parent','parts','ids'))
        old={'family':'attention' if g['family']=='context_attention' else ('kernel' if g['family']=='context_kernel' else g['family']),
             'input':'expert_contrast','head':g['head'],'pc':g['pc']}
        super().__init__(old,*self.training_data,seed)
        self.ids=np.asarray(data['fit_ids']).copy()
        self.full_memory=tuple(data['fit_'+k].copy() for k in ('x','y','parent','parts','ids','sizes'))
        self.episodes=[]
        if g['family'].startswith('context'):
            for e in range(int(data['episode_count'])):
                query=tuple(data[f'e{e}_query_'+k] for k in ('x','y','parent','parts','ids','sizes'))
                memory=tuple(data[f'e{e}_memory_'+k] for k in ('x','y','parent','parts','ids','sizes'))
                disjoint(query[4],memory[4]);self.episodes.append((query,memory))
            if g['family']=='context_attention':self.net=ContextNet(self.support.shape[1],8,old)
        self.source_graph=dict(g)
    def features(self,x,p,parts):
        if self.struct['input']=='reliability':
            counts=np.broadcast_to(self.current_sizes,len(x))
            return np.c_[x,np.log(counts/self.total_fit),parts-p[:,None]]
        return np.c_[x,parts-p[:,None]]
    def normalized(self,x,p,parts,sizes):
        self.current_sizes=sizes
        return np.clip((self.features(x,p,parts)-self.center)/self.scale,-8,8)
    def memory_tensor(self,memory):
        x,y,p,parts,ids,sizes=memory
        a=self.normalized(x,p,parts,sizes)
        return torch.tensor(a,dtype=torch.float32),torch.tensor((y-p)/self.error_scale,dtype=torch.float32)
    def correction(self,x,p,parts,sizes=None,memory=None):
        a=self.normalized(x,p,parts,self.total_fit if sizes is None else sizes)
        family=self.struct['family']
        if family=='context_kernel':
            mem=self.full_memory if memory is None else memory
            support=self.normalized(mem[0],mem[2],mem[3],mem[5]);residual=(mem[1]-mem[2])/self.error_scale
            distance=((a[:,None,:]-support[None,:,:])**2).mean(2)
            ix=np.argsort(distance,axis=1)[:,:min(48,len(support))];d=np.take_along_axis(distance,ix,1)
            w=np.exp(-d/np.maximum(np.median(d,axis=1,keepdims=True),.1));values=residual[ix]
            order=np.argsort(values,axis=1);values=np.take_along_axis(values,order,1);w=np.take_along_axis(w,order,1)
            mi=(np.cumsum(w,axis=1)>=w.sum(1,keepdims=True)/2).argmax(1)
            return values[np.arange(len(values)),mi]*self.error_scale
        if self.net is None:return (np.c_[np.ones(len(a)),a]@self.coeff)*self.error_scale
        self.net.eval()
        if family=='context_attention':self.net.memory=self.memory_tensor(self.full_memory if memory is None else memory)
        with torch.enable_grad():out=self.net.infer(torch.tensor(a,dtype=torch.float32),False)[0].detach().numpy()
        return out*self.error_scale
    def training_batch(self,rng):
        if self.struct['family']=='context_attention':
            e=int(torch.randint(len(self.episodes),(1,),generator=rng));q,mem=self.episodes[e]
            ix=torch.randint(len(q[0]),(64,),generator=rng).numpy()
            self.net.memory=self.memory_tensor(mem)
            a=self.normalized(q[0][ix],q[2][ix],q[3][ix],q[5][ix]);z=(q[1][ix]-q[2][ix])/self.error_scale
            return torch.tensor(a,dtype=torch.float32),torch.tensor(z,dtype=torch.float32)
        ix=torch.randint(len(self.tx),(64,),generator=rng);return self.tx[ix],self.ty[ix]

def optimize(m,steps,callback=None,seed=20261001):
    if m.net is None:
        if callback:callback(1)
        return
    rng=torch.Generator().manual_seed(seed+11);opt=torch.optim.AdamW(m.net.parameters(),lr=.001,weight_decay=.01)
    for step in range(1,steps+1):
        m.net.train();xx,zz=m.training_batch(rng);out,h,direct=m.net.infer(xx,True)
        loss=(out-zz).abs().mean()+.25*(direct-zz).abs().mean()
        if m.struct['head']=='sign_magnitude':
            logits=m.net.head(h);loss=loss+.1*nn.functional.binary_cross_entropy_with_logits(2*logits[:,0],(zz>0).float())
            loss=loss+.1*(nn.functional.softplus(logits[:,1])-zz.abs()).abs().mean()
        if m.struct['pc']:
            reconstruction=m.net.decoder(torch.cat([h,zz[:,None]],1))
            loss=loss+.05*(reconstruction-xx[:,-8:]).square().mean()
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.net.parameters(),2.);opt.step()
        if callback and (step%50==0 or step==steps):callback(step)

def fit(g,data,seed,steps=300):
    m=Adapter(g,data,seed);q,qy,qp,parts,ids=[data['query_'+k] for k in ('x','y','parent','parts','ids')]
    disjoint(m.ids,ids);best=wmape(qy,qp);chosen=0;mix=0.;state=None;curves=[{'step':0,'selection_wmape':best,'mix':0.,'parent_control':True}]
    def check(step):
        nonlocal best,chosen,mix,state
        correction=m.correction(q,qp,parts);scores=[(a,wmape(qy,np.maximum(qp+a*correction,1e-6))) for a in (0.,.25,.5,1.)]
        alpha,value=min(scores,key=lambda s:s[1]);nzalpha,nzvalue=min(scores[1:],key=lambda s:s[1])
        # Context diagnostics also obey the nested episode boundary.
        if g['family'].startswith('context'):
            errors=[]
            for query,memory in m.episodes:
                cp=m.correction(query[0],query[2],query[3],query[5],memory)
                errors.append(float(np.abs(query[1]-query[2]-cp).mean()))
            fit_error=float(np.mean(errors));diagnostic='episode_query_fit_not_neural_OOF'
        else:
            x,y,p,b,fitids=m.training_data
            fit_error=float(np.abs(y-p-m.correction(x,p,b,m.teacher_sizes)).mean());diagnostic='fit_in_sample_not_neural_OOF'
        curves.append({'step':step,'selection_wmape':value,'mix':alpha,'best_nonzero_mix':nzalpha,'best_nonzero_wmape':nzvalue,
                       'training_residual_mae':fit_error,'training_diagnostic_scope':diagnostic})
        if value<best-1e-7:best=value;chosen=step;mix=alpha;state=None if m.net is None else copy.deepcopy(m.net.state_dict())
    optimize(m,steps,check,seed)
    if state is not None:m.net.load_state_dict(state)
    m.mix=mix;p=m.predict(q,qp,parts,ids)
    nonzero=min(c['best_nonzero_wmape'] for c in curves if not c.get('parent_control'))
    return m,{'selected_steps':chosen,'mix':mix,'curves':curves,'search_wmape':wmape(qy,p),'parent_wmape':wmape(qy,qp),
             'score_delta_vs_same_nested_T2':50*(wmape(qy,qp)-wmape(qy,p)),
             'nonzero_delta_vs_same_nested_T2':50*(wmape(qy,qp)-nonzero),
             'query_labels_in_inference':False,'context_episode_teacher_excludes_query':True,
             'fit_diagnostic_not_independent_validation':True}
