"""Small device-explicit core. No scheduling, remote calls, query truth or continuation defaults.

Caller supplies an admitted finite endpoint and immutable source/data/role binding.
The research worker must validate that binding before constructing this engine.
"""
from __future__ import annotations
import copy, random
import numpy as np
import torch
from concept_model import ConceptModel,penalties,objective,require
from state_tools import cpu_tree,digest,rng_state,restore_rng,runtime_identity,grad_group_norm

def make_optimizer(model):
    return torch.optim.AdamW([
        {'params':list(model.encoder.parameters()),'name':'encoder'},
        {'params':list(model.coefficient_head.parameters()),'name':'coefficient_head'},
        {'params':[model.category_intercepts],'name':'category_intercepts'}],
        lr=.001,weight_decay=.0001,foreach=False,fused=False)

def validate_optimizer(model,opt,step):
    groups=[list(model.encoder.parameters()),list(model.coefficient_head.parameters()),[model.category_intercepts]]
    require([v['name'] for v in opt.param_groups]==['encoder','coefficient_head','category_intercepts'],'Optimizer names')
    for group,parameters in zip(opt.param_groups,groups):
        require(len(group['params'])==len(parameters) and all(a is b for a,b in zip(group['params'],parameters)),'Optimizer objects')
        require(group['lr']==.001 and group['weight_decay']==.0001 and group['foreach'] is False and group['fused'] is False,'Optimizer recipe')
        for parameter in parameters:
            state=opt.state.get(parameter,{})
            if step==0:require(not state,'No inherited cold moments');continue
            require(set(state)=={'step','exp_avg','exp_avg_sq'} and float(state['step'])==step,'All Adam ages')
            for key in ('exp_avg','exp_avg_sq'):
                v=state[key]
                require(v.shape==parameter.shape and v.device==parameter.device and bool(torch.isfinite(v).all()),'Finite colocated moments')

class ConceptEngine:
    def __init__(self,statistics,fit_concepts,fit_category,fit_targets,fit_ids,*,
                 arm,seed,scope_binding,max_updates,device='cpu'):
        require(arm in ('P','C','J'),'P/C/J')
        require(type(max_updates) is int and 0<=max_updates<=6000,'Explicit finite endpoint')
        require(isinstance(scope_binding,dict) and bool(scope_binding),'Required caller source/data/role binding')
        self.device=torch.device(device);self.arm=arm;self.seed=int(seed);self.max_updates=max_updates
        require(self.device.type in ('cpu','cuda'),'CPU or CUDA')
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        if self.device.type=='cuda':torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True)
        self.model=ConceptModel(statistics).to(self.device)
        self.optimizer=make_optimizer(self.model)
        self.x=torch.as_tensor(fit_concepts,dtype=torch.float64,device=self.device)
        self.c=torch.as_tensor(fit_category,dtype=torch.long,device=self.device)
        self.y=torch.as_tensor(fit_targets,dtype=torch.float64,device=self.device)
        self.model.chart(self.x,self.c)
        require(self.y.shape==(len(self.x),2) and bool(torch.isfinite(self.y).all() and (self.y>0).all()),'FIT targets only')
        ids=[str(v) for v in fit_ids];require(len(ids)==len(self.x)==len(set(ids)),'FIT IDs')
        self.row_generator=torch.Generator(device='cpu').manual_seed(seed)
        self.immutable={'arm':arm,'seed':seed,'scope_binding':copy.deepcopy(scope_binding),
                        'FIT_concepts':digest(self.x),'FIT_category':digest(self.c),
                        'FIT_targets':digest(self.y),'ordered_FIT_ids':digest(ids)}
        self.statistic_digest=digest(self.model.statistics());self.runtime=runtime_identity(self.device)
        self.step=0;self.counts={'updates':0,'FIT_row_exposures':0,'input_derivative_calls':0,'parameter_backward_calls':0}

    def computational_state(self):
        return {'model':cpu_tree(self.model.state_dict()),'optimizer':cpu_tree(self.optimizer.state_dict()),
                'RNG':rng_state(),'row_generator':self.row_generator.get_state().clone(),
                'step':self.step,'counts':copy.deepcopy(self.counts)}

    def snapshot(self):
        require(digest(self.model.statistics())==self.statistic_digest,'Frozen FIT statistics')
        validate_optimizer(self.model,self.optimizer,self.step)
        s={'schema':'concept_complete_checkpoint_v1','immutable':copy.deepcopy(self.immutable),
           'runtime':copy.deepcopy(self.runtime),'statistics_digest':self.statistic_digest,
           'computational_state':self.computational_state()}
        s['complete_state_sha256']=digest(s)
        return s

    def restore(self,snapshot,from_step):
        require(snapshot.get('schema')=='concept_complete_checkpoint_v1','Checkpoint schema')
        require(digest({k:v for k,v in snapshot.items() if k!='complete_state_sha256'})==snapshot['complete_state_sha256'],'Complete checkpoint digest')
        require(snapshot['immutable']==self.immutable and snapshot['runtime']==self.runtime,'Exact source/FIT/role/runtime')
        c=snapshot['computational_state'];require(c['step']==from_step<=self.max_updates,'Actual completed origin')
        self.model.load_state_dict(c['model'],strict=True);self.optimizer.load_state_dict(c['optimizer'])
        self.row_generator.set_state(c['row_generator']);self.step=c['step'];self.counts=copy.deepcopy(c['counts'])
        restore_rng(c['RNG'],self.device)
        require(self.counts=={'updates':self.step,'FIT_row_exposures':128*self.step,
                            'input_derivative_calls':2*self.step,'parameter_backward_calls':self.step},'Restored counters')
        require(snapshot['statistics_digest']==self.statistic_digest==digest(self.model.statistics()),'Saved statistics')
        validate_optimizer(self.model,self.optimizer,self.step)
        require(digest(self.computational_state())==digest(c),'All model/optimizer/RNG state exact')

    def update(self):
        require(self.step<self.max_updates,'Explicit finite endpoint exhausted')
        idx=torch.randint(len(self.x),(128,),generator=self.row_generator)
        take=idx.to(self.device);h,c=self.model.chart(self.x[take],self.c[take],True)
        pred,g,theta,ratio=self.model.components(h,c)
        match,zero,jac=penalties(h,g,theta,True)
        loss,mae=objective(self.arm,pred,self.y[take],self.model.units,match,zero)
        self.optimizer.zero_grad(set_to_none=True);loss.backward()
        grads={'encoder':grad_group_norm(self.model.encoder.parameters()),
               'coefficient_head':grad_group_norm(self.model.coefficient_head.parameters()),
               'category_intercepts':grad_group_norm([self.model.category_intercepts])}
        norm=float(torch.nn.utils.clip_grad_norm_(self.model.parameters(),5.))
        require(all(np.isfinite(v) for v in [float(loss.detach()),norm,*grads.values()]),'Finite gradients/loss')
        self.optimizer.step();self.step+=1
        self.counts={'updates':self.step,'FIT_row_exposures':128*self.step,
                     'input_derivative_calls':2*self.step,'parameter_backward_calls':self.step}
        require(all(bool(torch.isfinite(p).all()) for p in self.model.parameters()),'Finite updated weights')
        return {'step':self.step,'arm':self.arm,'MAE_FIT_units':float(mae.detach()),'R_match':float(match.detach()),
                'R_zero':float(zero.detach()),'objective':float(loss.detach()),'gradient_groups':grads,
                'gradient_norm':norm,'batch_indices_sha256':digest(idx),
                'clip_fraction':float(((ratio<=-6)|(ratio>=6)).double().mean()),'counts':copy.deepcopy(self.counts)}

    def predict(self,concepts,category,batch_size=128):
        before=digest(self.computational_state())
        x=torch.as_tensor(concepts,dtype=torch.float64,device=self.device)
        c=torch.as_tensor(category,dtype=torch.long,device=self.device)
        with torch.inference_mode():
            y=torch.cat([self.model(x[s:s+batch_size],c[s:s+batch_size]).cpu() for s in range(0,len(x),batch_size)])
        require(digest(self.computational_state())==before,'Decode no parameters/optimizer/RNG mutation')
        return y
