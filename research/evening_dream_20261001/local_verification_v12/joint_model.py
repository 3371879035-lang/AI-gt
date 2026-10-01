"""FIT-only auxiliary Iron supervision with protected Time-task gradients.

Plain dual/rate coordinates already exist in history and are controls here.
The new intervention is one-sided projection of conflicting auxiliary gradients
on the shared trunk, plus a dedicated Time head that receives only Time loss.
Projection is a first-order gradient condition, not a guarantee of generalization
or monotonic loss under AdamW. Query targets never enter this trained object.
"""
import copy
import numpy as np
import torch
from torch import nn
from common import disjoint
from expert_model import ExpertModel
from factor_model import FactorNet
from residual import wmape

DOMAINS={'family':['joint_product','joint_attention'],'target':['time_only','independent','coupled_rate'],
         'update':['sum','protected_aux'],'pc':[False,True]}
DEFAULT={'family':'joint_product','target':'independent','update':'protected_aux','pc':True}

def critic(g):
    if set(g)!=set(DOMAINS) or any(g[k] not in v for k,v in DOMAINS.items()):raise ValueError('Undeclared joint-gradient graph')
    if g['target']=='time_only' and g['update']!='sum':raise ValueError('Inactive projection is not a new graph')

def project_auxiliary(primary,auxiliary):
    dot=sum((a*b).sum() for a,b in zip(primary,auxiliary));norm=sum(a.square().sum() for a in primary)
    coeff=torch.minimum(dot,torch.zeros_like(dot))/norm.clamp_min(1e-12)
    return [b-coeff*a for a,b in zip(primary,auxiliary)],float(dot.detach()),float(norm.detach())

class JointModel(ExpertModel):
    def __init__(self,g,d,seed):
        critic(g)
        if any(k.startswith('query_') and 'iron' in k.lower() for k in d):raise ValueError('Query Iron target forbidden')
        super().__init__({'family':'expert_gate','head':'mixture','supervision':'absolute','pc':False},d,seed)
        self.graph=dict(g);x,y,p,parts,ids,sizes=self.training
        if d['fit_iron'].shape!=d['fit_y'].shape or d['aug_iron'].shape!=y.shape:raise ValueError('FIT Iron shape')
        if not np.array_equal(d['aug_iron'],np.tile(d['fit_iron'],3)):raise ValueError('Paired Iron identity differs')
        if (d['aug_iron']<=0).any() or not np.isfinite(d['aug_iron']).all() or (y<=0).any():raise ValueError('Positive FIT labels required')
        self.iron_scale=max(float(np.std(d['fit_iron'])),1.)
        coord=np.log(d['fit_iron']/d['fit_y']) if g['target']=='coupled_rate' else np.log(d['fit_iron'])
        self.aux_center=float(coord.mean());self.aux_scale=max(float(coord.std()),.01)
        torch.manual_seed(seed)
        self.net=FactorNet({'family':'factor_attention' if g['family']=='joint_attention' else 'factor_product','pc':g['pc']},self.tx.shape[1])
        self.net.aux_head=nn.Linear(16,1);nn.init.zeros_(self.net.aux_head.weight);nn.init.zeros_(self.net.aux_head.bias)
        self.tp=torch.tensor(p,dtype=torch.float32);self.tiron=torch.tensor(d['aug_iron'],dtype=torch.float32)
        self.optimization_feedback=[]

    def iron_output(self,z,time):
        log=self.aux_center+self.aux_scale*self.net.aux_head(z)[:,0]
        aux=torch.exp(log.clamp(-20,20))
        return aux*time.clamp_min(1e-6) if self.graph['target']=='coupled_rate' else aux

    def correction(self,x,p,parts,sizes=None):
        a=self.normalized(x,p,parts,self.total_fit if sizes is None else sizes);self.net.eval()
        with torch.enable_grad():return self.net.infer(torch.tensor(a,dtype=torch.float32),False)[0].detach().numpy()*self.error_scale

def optimize(m,steps,callback=None,seed=20261001):
    rng=torch.Generator().manual_seed(seed+11);opt=torch.optim.AdamW(m.net.parameters(),lr=.001,weight_decay=.01)
    named=list(m.net.named_parameters());params=[p for _,p in named];shared=[i for i,(n,_) in enumerate(named) if not n.startswith(('head.','aux_head.'))]
    for step in range(1,steps+1):
        rows=torch.randint(m.total_fit,(64,),generator=rng);ix=torch.cat([rows+k*m.total_fit for k in range(3)])
        xx,yy=m.tx[ix],m.ty[ix];mask=(torch.rand(xx.shape,generator=rng)>.15).float();m.net.train()
        out,h,direct,z=m.net.infer(xx,True,xx*mask)
        primary=(out-yy).abs().mean()+.25*(direct-yy).abs().mean()
        if m.graph['pc']:primary=primary+.05*(m.net.decoder(h)-xx).square().mean()
        auxiliary=None;dot=norm=0.;cos=0.;projected=False
        if m.graph['target']!='time_only':
            iron=m.iron_output(z,m.tp[ix]+out*m.error_scale)
            auxiliary=((iron-m.tiron[ix]).abs()/m.iron_scale).mean()
        pg=torch.autograd.grad(primary,params,allow_unused=True,retain_graph=auxiliary is not None)
        ag=torch.autograd.grad(auxiliary,params,allow_unused=True) if auxiliary is not None else [None]*len(params)
        pz=[torch.zeros_like(p) if a is None else a for p,a in zip(params,pg)]
        az=[torch.zeros_like(p) if a is None else a for p,a in zip(params,ag)]
        if auxiliary is not None:
            projected_values,dot,norm=project_auxiliary([pz[i] for i in shared],[az[i] for i in shared])
            aux_norm=sum(float(az[i].square().sum()) for i in shared)
            cos=dot/max((norm*aux_norm)**.5,1e-12)
            if m.graph['update']=='protected_aux':
                for i,a in zip(shared,projected_values):az[i]=a
                for i,(name,_) in enumerate(named):
                    if name.startswith('head.'):az[i]=torch.zeros_like(params[i])
                projected=dot<0
        opt.zero_grad(set_to_none=True)
        for i,p in enumerate(params):
            if pg[i] is not None or ag[i] is not None:p.grad=pz[i]+.25*az[i]
        nn.utils.clip_grad_norm_(params,2.);opt.step()
        m.optimization_feedback.append({'step':step,'shared_gradient_cosine':cos,'shared_conflict':dot<0,
                                       'projection_applied':projected,'auxiliary_active':auxiliary is not None})
        if callback and (step%50==0 or step==steps):callback(step)

def fit(g,d,seed,steps=300):
    if any(k.startswith('query_') and 'iron' in k.lower() for k in d):raise ValueError('Query Iron forbidden')
    m=JointModel(g,{k:v for k,v in d.items() if k.startswith(('fit_','aug_'))},seed)
    q,qy,qp,parts,ids=[d['query_'+k] for k in ('x','y','parent','parts','ids')]
    disjoint(m.ids,ids);best=wmape(qy,qp);control=wmape(qy,d['reference_prediction']);chosen=0;mix=0.;state=None
    curves=[{'step':0,'selection_wmape':best,'mix':0.,'parent_control':True}]
    def check(step):
        nonlocal best,chosen,mix,state
        c=m.correction(q,qp,parts);scores=[(a,wmape(qy,np.maximum(qp+a*c,1e-6))) for a in (0.,.25,.5,1.)]
        alpha,value=min(scores,key=lambda t:t[1]);nza,nz=min(scores[1:],key=lambda t:t[1]);m.net.eval()
        with torch.enable_grad():out,h,direct,z=m.net.infer(m.tx,False)
        iron=m.iron_output(z,m.tp+out*m.error_scale)
        feedback=m.optimization_feedback[-50:]
        curves.append({'step':step,'selection_wmape':value,'mix':alpha,'best_nonzero_wmape':nz,'best_nonzero_mix':nza,
            'training_Time_residual_mae':float((out-m.ty).abs().mean().detach()*m.error_scale),
            'training_Iron_auxiliary_mae_diagnostic':float((iron-m.tiron).abs().mean().detach()),
            'shared_gradient_cosine_mean':float(np.mean([r['shared_gradient_cosine'] for r in feedback])),
            'shared_gradient_conflict_fraction':float(np.mean([r['shared_conflict'] for r in feedback])),
            'projection_fraction':float(np.mean([r['projection_applied'] for r in feedback])),
            'latent_PC_step_norm':float((z-h).square().mean().sqrt().detach()),'training_diagnostic_not_neural_OOF':True})
        if value<best-1e-7:best=value;chosen=step;mix=alpha;state=copy.deepcopy(m.net.state_dict())
    optimize(m,steps,check,seed)
    if state is not None:m.net.load_state_dict(state)
    m.mix=mix;pred=m.predict(q,qp,parts,ids);nz=min(c['best_nonzero_wmape'] for c in curves if not c.get('parent_control'))
    return m,{'selected_steps':chosen,'mix':mix,'curves':curves,'search_wmape':wmape(qy,pred),'parent_wmape':wmape(qy,qp),
        'matched_stronger_local_history_wmape':control,'score_delta_vs_same_nested_T2':50*(wmape(qy,qp)-wmape(qy,pred)),
        'score_delta_vs_same_inner_stronger_history':50*(control-wmape(qy,pred)),
        'nonzero_delta_vs_same_nested_T2':50*(wmape(qy,qp)-nz),'nonzero_delta_vs_same_inner_stronger_history':50*(control-nz),
        'FIT_only_Iron_auxiliary':True,'deployment_Iron_unchanged':True,'combined_absolute_score_computed':False,
        'query_labels_in_training':False,'query_labels_in_inference':False,'projection_not_a_generalization_guarantee':True}
