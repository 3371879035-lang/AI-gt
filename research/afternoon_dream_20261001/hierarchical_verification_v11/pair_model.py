"""Antisymmetric residual differences and lawful episodic reference inference.

Unlike a global memory-value attention head, this learns a comparison between
two unlabeled feature/teacher contexts. FIT residual labels enter pair targets
and the final reference aggregation, never the comparator input. Episode queries
must be absent from every teacher forming that episode's support memory.
"""
import copy
import numpy as np
import torch
from torch import nn
from common import disjoint
from expert_model import ExpertModel
from factor_model import FactorNet
from residual import wmape

DOMAINS={'family':['pair_product','pair_attention'],'comparison':['potential','odd_conditioned'],
         'aggregate':['weighted_median','weighted_mean'],'pc':[False,True]}
DEFAULT={'family':'pair_product','comparison':'potential','aggregate':'weighted_median','pc':True}

def critic(g):
    if set(g)!=set(DOMAINS) or any(g[k] not in v for k,v in DOMAINS.items()):raise ValueError('Undeclared pair-reference graph')

def neighbors(query,memory,k):
    distance=((query[:,None,:22]-memory[None,:,:22])**2).mean(2)
    ix=np.argsort(distance,axis=1)[:,:min(k,len(memory))]
    d=np.take_along_axis(distance,ix,1);w=np.exp(-d/np.maximum(np.median(d,axis=1,keepdims=True),.1))
    return ix,w

def aggregate(values,weights,mode):
    if mode=='weighted_mean':return (values*weights).sum(1)/weights.sum(1)
    order=np.argsort(values,axis=1);v=np.take_along_axis(values,order,1);w=np.take_along_axis(weights,order,1)
    middle=(np.cumsum(w,axis=1)>=w.sum(1,keepdims=True)/2).argmax(1)
    return v[np.arange(len(v)),middle]

class PairModel(ExpertModel):
    def __init__(self,g,d,seed):
        critic(g)
        super().__init__({'family':'expert_gate','head':'mixture','supervision':'absolute','pc':False},d,seed)
        self.graph=dict(g);self.full_memory=tuple(d['fit_'+k].copy() for k in ('x','y','parent','parts','ids','sizes'))
        self.episodes=[];self.episode_tensors=[]
        if int(d.get('episode_count',0))!=3:raise ValueError('Three audited nested episodes required')
        lookup={identity:i for i,identity in enumerate(self.ids)}
        for e in range(3):
            q=tuple(d[f'e{e}_query_'+k].copy() for k in ('x','y','parent','parts','ids','sizes'))
            mem=tuple(d[f'e{e}_memory_'+k].copy() for k in ('x','y','parent','parts','ids','sizes'))
            disjoint(q[4],mem[4])
            if set(q[4])|set(mem[4])!=set(self.ids):raise ValueError('Episode contains an unaudited row')
            for rows in (q,mem):
                ix=np.array([lookup[i] for i in rows[4]])
                if not np.array_equal(rows[0],d['fit_x'][ix]) or not np.array_equal(rows[1],d['fit_y'][ix]):raise ValueError('Episode features/labels do not match FIT identities')
                if (rows[5]<=0).any() or (rows[5]>=self.total_fit).any():raise ValueError('Non-nested teacher size')
            qa=self.normalized(q[0],q[2],q[3],q[5]);ma=self.normalized(mem[0],mem[2],mem[3],mem[5])
            ix,_=neighbors(qa,ma,16)
            self.episode_tensors.append((torch.tensor(qa,dtype=torch.float32),torch.tensor(ma,dtype=torch.float32),
                torch.tensor((q[1]-q[2])/self.error_scale,dtype=torch.float32),
                torch.tensor((mem[1]-mem[2])/self.error_scale,dtype=torch.float32),torch.tensor(ix)))
            self.episodes.append((q,mem))
        torch.manual_seed(seed);dims=self.tx.shape[1]*(2 if g['comparison']=='odd_conditioned' else 1)
        self.net=FactorNet({'family':'factor_attention' if g['family']=='pair_attention' else 'factor_product','pc':g['pc']},dims)
        self.training_feedback=[]

    def compare(self,q,mem,training=False,rng=None):
        if self.graph['comparison']=='potential':a,b=q,mem
        else:
            mid=(q+mem)/2;delta=q-mem;a=torch.cat([mid,delta],1);b=torch.cat([mid,-delta],1)
        mask=(torch.rand(a.shape,generator=rng)>.15).float() if training else None
        x,h,direct,z=self.net.infer(a,training,a*mask if training else None)
        y,hb,db,zb=self.net.infer(b,training,b*mask if training else None)
        scale=.5 if self.graph['comparison']=='odd_conditioned' else 1.
        rec=(self.net.decoder(h)-a).square().mean()+(self.net.decoder(hb)-b).square().mean() if self.graph['pc'] else x.sum()*0
        return scale*(x-y),scale*(direct-db),rec/2,(z-h).square().mean().sqrt()

    def correction(self,x,p,parts,sizes=None,memory=None):
        mem=self.full_memory if memory is None else memory;self.net.eval()
        q=self.normalized(x,p,parts,self.total_fit if sizes is None else sizes)
        support=self.normalized(mem[0],mem[2],mem[3],mem[5]);ix,weights=neighbors(q,support,48)
        residual=(mem[1]-mem[2])/self.error_scale
        if self.graph['comparison']=='potential':
            def eval_potential(a):
                pieces=[]
                for start in range(0,len(a),256):
                    with torch.enable_grad():pieces.append(self.net.infer(torch.tensor(a[start:start+256],dtype=torch.float32),False)[0].detach().numpy())
                return np.concatenate(pieces)
            delta=eval_potential(q)[:,None]-eval_potential(support)[ix]
        else:
            qa=np.repeat(q,ix.shape[1],axis=0);ma=support[ix].reshape(-1,support.shape[1]);pieces=[]
            for start in range(0,len(qa),256):
                with torch.enable_grad():out=self.compare(torch.tensor(qa[start:start+256],dtype=torch.float32),torch.tensor(ma[start:start+256],dtype=torch.float32),False)[0]
                pieces.append(out.detach().numpy())
            delta=np.concatenate(pieces).reshape(ix.shape)
        return aggregate(residual[ix]+delta,weights,self.graph['aggregate'])*self.error_scale

def optimize(m,steps,callback=None,seed=20261001):
    rng=torch.Generator().manual_seed(seed+11);opt=torch.optim.AdamW(m.net.parameters(),lr=.001,weight_decay=.01)
    for step in range(1,steps+1):
        e=int(torch.randint(3,(1,),generator=rng));q,mem,qr,mr,near=m.episode_tensors[e]
        rows=torch.randint(len(q),(64,),generator=rng);cols=torch.randint(near.shape[1],(64,),generator=rng);mi=near[rows,cols]
        target=qr[rows]-mr[mi];m.net.train();out,direct,recon,movement=m.compare(q[rows],mem[mi],True,rng)
        loss=(out-target).abs().mean()+.25*(direct-target).abs().mean()
        if m.graph['pc']:loss=loss+.05*recon
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.net.parameters(),2.);opt.step()
        m.training_feedback.append({'step':step,'paired_residual_difference_mae':float((out-target).abs().mean().detach()*m.error_scale),
            'latent_PC_step_norm':float(movement.detach()),'reconstruction_mse':float(recon.detach())})
        if callback and (step%50==0 or step==steps):callback(step)

def fit(g,d,seed,steps=300):
    training={k:v for k,v in d.items() if k.startswith(('fit_','aug_','e0_','e1_','e2_')) or k=='episode_count'}
    m=PairModel(g,training,seed);q,qy,qp,parts,ids=[d['query_'+k] for k in ('x','y','parent','parts','ids')]
    disjoint(m.ids,ids);best=wmape(qy,qp);control=wmape(qy,d['reference_prediction']);chosen=0;mix=0.;state=None
    curves=[{'step':0,'selection_wmape':best,'mix':0.,'parent_control':True}]
    def check(step):
        nonlocal best,chosen,mix,state
        c=m.correction(q,qp,parts);scores=[(a,wmape(qy,np.maximum(qp+a*c,1e-6))) for a in (0.,.25,.5,1.)]
        alpha,value=min(scores,key=lambda t:t[1]);nza,nz=min(scores[1:],key=lambda t:t[1]);feedback=m.training_feedback[-50:]
        curves.append({'step':step,'selection_wmape':value,'mix':alpha,'best_nonzero_wmape':nz,'best_nonzero_mix':nza,
            'training_pair_difference_mae':float(np.mean([r['paired_residual_difference_mae'] for r in feedback])),
            'latent_PC_step_norm':float(np.mean([r['latent_PC_step_norm'] for r in feedback])),
            'reconstruction_mse':float(np.mean([r['reconstruction_mse'] for r in feedback])),
            'query_correction_std':float(c.std()),'training_diagnostic_not_neural_OOF':True})
        if value<best-1e-7:best=value;chosen=step;mix=alpha;state=copy.deepcopy(m.net.state_dict())
    optimize(m,steps,check,seed)
    if state is not None:m.net.load_state_dict(state)
    m.mix=mix;pred=m.predict(q,qp,parts,ids);nz=min(c['best_nonzero_wmape'] for c in curves if not c.get('parent_control'))
    return m,{'selected_steps':chosen,'mix':mix,'curves':curves,'search_wmape':wmape(qy,pred),'parent_wmape':wmape(qy,qp),
        'matched_stronger_local_history_wmape':control,'score_delta_vs_same_nested_T2':50*(wmape(qy,qp)-wmape(qy,pred)),
        'score_delta_vs_same_inner_stronger_history':50*(control-wmape(qy,pred)),
        'nonzero_delta_vs_same_nested_T2':50*(wmape(qy,qp)-nz),'nonzero_delta_vs_same_inner_stronger_history':50*(control-nz),
        'comparison_inputs_contain_no_residual_labels':True,'episode_targets_are_training_FIT_labels':True,
        'external_query_labels_in_training':False,'query_labels_in_inference':False,'nested_teacher_queries_excluded':True}
