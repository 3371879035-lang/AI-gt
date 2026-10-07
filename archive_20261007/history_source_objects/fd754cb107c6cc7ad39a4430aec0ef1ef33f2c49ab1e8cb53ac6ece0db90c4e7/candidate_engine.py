"""Device-explicit bounded candidate engine, complete cold-state restoration.

No query features/targets, external model, transport, or automatic continuation.
This module has no scientific admission fallback. Call the pure contract first.
"""
from __future__ import annotations
import copy
import hashlib
import os
import random
import time
import numpy as np
import torch
from coefficient_model import CoefficientModel, coefficient_penalties, objective, physical_loss
from candidate_contract import require, validate_binding


def cpu_tree(value):
    if isinstance(value, torch.Tensor): return value.detach().cpu().clone()
    if isinstance(value, dict): return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list): return [cpu_tree(v) for v in value]
    if isinstance(value, tuple): return tuple(cpu_tree(v) for v in value)
    return copy.deepcopy(value)


def digest(value):
    h = hashlib.sha256()
    def visit(v):
        if isinstance(v, torch.Tensor):
            a=v.detach().cpu().contiguous().numpy()
            h.update(b'T'+str(a.dtype).encode()+repr(a.shape).encode()+a.tobytes())
        elif isinstance(v, dict):
            h.update(b'D')
            for k in sorted(v): visit(k);visit(v[k])
        elif isinstance(v, (list, tuple)):
            h.update(b'L' if isinstance(v,list) else b'U')
            for x in v:visit(x)
            h.update(b'E')
        else:h.update((type(v).__name__+':'+repr(v)+';').encode('utf-8'))
    visit(value);return h.hexdigest()


def rng_state():
    n=np.random.get_state()
    return dict(python=random.getstate(),numpy=dict(name=n[0],keys=torch.from_numpy(n[1].astype(np.int64)),
        pos=n[2],has_gauss=n[3],cached=n[4]),torch_CPU=torch.get_rng_state().clone(),
        torch_CUDA=[v.cpu().clone() for v in torch.cuda.get_rng_state_all()] if torch.cuda.is_initialized() else [])


def restore_rng(rng, device):
    require(set(rng)=={'python','numpy','torch_CPU','torch_CUDA'},'Every RNG exact fields')
    random.setstate(rng['python']);n=rng['numpy']
    np.random.set_state((n['name'],n['keys'].numpy().astype(np.uint32),n['pos'],n['has_gauss'],n['cached']))
    torch.set_rng_state(rng['torch_CPU'])
    if device.type=='cuda':
        require(torch.cuda.is_initialized() and len(rng['torch_CUDA'])==torch.cuda.device_count(),'Every CUDA RNG restore')
        torch.cuda.set_rng_state_all(rng['torch_CUDA'])
    else:require(not rng['torch_CUDA'],'CPU restore cannot silently drop CUDA state')


def runtime_identity(device):
    return dict(torch=str(torch.__version__),numpy=str(np.__version__),cuda=torch.version.cuda,
        device_type=device.type,device_index=device.index,
        deterministic=torch.are_deterministic_algorithms_enabled(),
        CUBLAS_WORKSPACE_CONFIG=os.environ.get('CUBLAS_WORKSPACE_CONFIG'))


def make_optimizer(model):
    return torch.optim.AdamW([
        dict(params=list(model.encoder.parameters()),name='encoder'),
        dict(params=list(model.coefficient_head.parameters()),name='coefficient_head'),
        dict(params=[model.category_intercepts],name='category_intercepts')],
        lr=.001,weight_decay=.0001,foreach=False,fused=False)


def validate_optimizer(model,opt,step):
    groups=[list(model.encoder.parameters()),list(model.coefficient_head.parameters()),[model.category_intercepts]]
    require([g['name'] for g in opt.param_groups]==['encoder','coefficient_head','category_intercepts'],'Stable optimizer groups')
    for g,params in zip(opt.param_groups,groups):
        require(g['lr']==.001 and g['weight_decay']==.0001 and g['foreach'] is False and g['fused'] is False,'Fixed optimizer recipe')
        require(len(g['params'])==len(params) and all(a is b for a,b in zip(g['params'],params)),'Exact optimizer parameter order')
        for p in params:
            s=opt.state.get(p,{})
            if step==0:require(not s,'Cold state has no inherited moments');continue
            require(set(s)=={'step','exp_avg','exp_avg_sq'} and float(s['step'])==step,'Every AdamW clock')
            for k in ('exp_avg','exp_avg_sq'):
                require(s[k].shape==p.shape and s[k].dtype==p.dtype and s[k].device==p.device
                    and bool(torch.isfinite(s[k]).all()),'Live moments same parameter device')


def grad_group_norm(parameters):
    return float(sum(float(p.grad.detach().double().square().sum()) for p in parameters if p.grad is not None)**.5)


class CandidateEngine:
    def __init__(self,binding,fit_x,fit_y,device,source_dir,admission_ref=None,request_ref=None):
        self.admission=validate_binding(binding,source_dir,admission_ref,request_ref)
        self.binding=copy.deepcopy(binding);self.device=torch.device(device)
        require((self.device.type=='cuda')==('cuda' in binding['mode'] or binding['mode'].startswith('scientific_')),
                'Production science explicitly CUDA; CPU engineering only')
        if self.device.type=='cuda':require(torch.cuda.is_initialized(),'Worker validates before CUDA init')
        if binding['mode']=='engineering_cpu_synthetic':require(len(fit_x)<=32,'Synthetic CPU primitive bound32rows')
        random.seed(binding['seed']);np.random.seed(binding['seed']);torch.random.default_generator.manual_seed(binding['seed'])
        if self.device.type=='cuda':torch.cuda.manual_seed_all(binding['seed'])
        torch.use_deterministic_algorithms(True)
        self.fit_x=fit_x.detach().to(self.device);self.fit_y=fit_y.detach().to(self.device)
        self.model=CoefficientModel(self.fit_x,self.fit_y).to(self.device)
        self.optimizer=make_optimizer(self.model)
        self.row_generator=torch.Generator(device='cpu').manual_seed(binding['seed'])
        self.step=0;self.counts=dict(updates=0,FIT_row_exposures=0,input_derivative_calls=0,parameter_backward_calls=0)
        self.immutable=dict(proposal=binding['proposal']['sha256'],source_hashes=binding['source_hashes'],
            scope_kind=binding['scope_kind'],scope_id=binding['scope_id'],arm=binding['arm'],seed=binding['seed'],
            FIT_tensor_sha256=digest(self.fit_x),FIT_targets_tensor_sha256=digest(self.fit_y),
            FIT_features=binding['FIT_features'],FIT_targets=binding['FIT_targets'],ordered_FIT_ids=binding['ordered_FIT_ids'])
        self.fixed_statistics_digest=digest(self.model.statistic_state())
        self.runtime=runtime_identity(self.device);self.hash_seconds=0.

    def _fixed(self):
        t=time.perf_counter();require(digest(self.model.statistic_state())==self.fixed_statistics_digest,'FIT statistics immutable')
        self.hash_seconds+=time.perf_counter()-t

    def computational_state(self):
        return dict(model=cpu_tree(self.model.state_dict()),optimizer=cpu_tree(self.optimizer.state_dict()),
            RNG=rng_state(),row_generator=self.row_generator.get_state().clone(),step=self.step,counts=copy.deepcopy(self.counts))

    def snapshot(self):
        self._fixed();validate_optimizer(self.model,self.optimizer,self.step)
        state=dict(schema='coefficient_complete_checkpoint_v1',immutable=copy.deepcopy(self.immutable),
            runtime=copy.deepcopy(self.runtime),computational_state=self.computational_state(),
            statistics_digest=self.fixed_statistics_digest,current_job=copy.deepcopy(self.binding))
        state['complete_state_sha256']=digest(state)
        return state

    def restore(self,snapshot):
        require(snapshot.get('schema')=='coefficient_complete_checkpoint_v1','Complete saved state schema')
        require(digest({k:v for k,v in snapshot.items() if k!='complete_state_sha256'})==snapshot['complete_state_sha256'],'Saved complete digest')
        require(snapshot['immutable']==self.immutable and snapshot['runtime']==self.runtime,'Exact source/data/role/runtime restore')
        c=snapshot['computational_state'];require(c['step']==self.binding['from_step'],'Resume actual segment origin')
        require(set(c)=={'model','optimizer','RNG','row_generator','step','counts'},'Complete computational state')
        self.model.load_state_dict(c['model'],strict=True);self.optimizer.load_state_dict(c['optimizer'])
        self.step=c['step'];self.counts=copy.deepcopy(c['counts']);self.row_generator.set_state(c['row_generator'])
        restore_rng(c['RNG'],self.device)
        require(self.counts==dict(updates=self.step,FIT_row_exposures=128*self.step,
            input_derivative_calls=2*self.step,parameter_backward_calls=self.step),'Every restored global work counter')
        self.fixed_statistics_digest=snapshot['statistics_digest'];self._fixed();validate_optimizer(self.model,self.optimizer,self.step)
        require(digest(self.computational_state())==digest(c),'Exact model/optimizer/allRNG/counters restore')

    def update(self):
        require(self.step < self.admission['admitted_end'],'Admitted segment budget exhausted')
        self._fixed();t=time.perf_counter()
        idx=torch.randint(len(self.fit_x),(128,),generator=self.row_generator,device='cpu')
        raw=self.fit_x[idx.to(self.device)];targets=self.fit_y[idx.to(self.device)]
        z,c=self.model.chart(raw,input_grad=True)
        pred,g,theta,log_ratio=self.model.components(z,c)
        matching,zero,jac=coefficient_penalties(z,theta,g,create_graph=True)
        loss,mae=objective(self.binding['arm'],pred,targets,self.model.units,matching,zero)
        self.optimizer.zero_grad(set_to_none=True);loss.backward()
        norms=dict(encoder=grad_group_norm(self.model.encoder.parameters()),
            coefficient_head=grad_group_norm(self.model.coefficient_head.parameters()),
            category_intercepts=grad_group_norm([self.model.category_intercepts]))
        norm=float(torch.nn.utils.clip_grad_norm_(self.model.parameters(),5.))
        require(all(np.isfinite(v) for v in [float(loss),float(mae),norm,*norms.values()]),'Finite gradient/loss')
        self.optimizer.step();self.step+=1
        self.counts['updates']+=1;self.counts['FIT_row_exposures']+=128
        self.counts['input_derivative_calls']+=2;self.counts['parameter_backward_calls']+=1
        self._fixed();validate_optimizer(self.model,self.optimizer,self.step)
        # No whole-state device->CPU hash in every update.
        require(all(bool(torch.isfinite(p).all()) for p in self.model.parameters()),'Finite updated network')
        unclipped=(log_ratio>-6)&(log_ratio<6)
        physical_jac=jac.double()*pred.double()[:,:,None]/self.model.units[None,:,None]*unclipped[:,:,None]
        return dict(step=self.step,arm=self.binding['arm'],engineering_only=self.admission['engineering_only'],
            physical_loss=float(mae.detach()),R_match=float(matching.detach()),R_zero=float(zero.detach()),
            loss=float(loss.detach()),gradient_norm=norm,gradient_groups_before_clip=norms,
            theta_RMS=float(theta.detach().double().square().mean().sqrt()),
            preclip_log_Jacobian_RMS=float(jac.detach().double().square().mean().sqrt()),
            physical_normalized_Jacobian_RMS=float(physical_jac.detach().square().mean().sqrt()),
            physical_log_clip_fraction=float((~unclipped).double().mean()),
            batch_indices=idx.tolist(),batch_indices_sha256=digest(idx),
            global_optimizer_step=self.step,elapsed_seconds=time.perf_counter()-t,counts=copy.deepcopy(self.counts))

    def run_to(self,end_step):
        require(type(end_step)is int and self.step<=end_step<=self.admission['admitted_end'],'Bounded completed endpoint')
        return [self.update() for _ in range(end_step-self.step)]

    def predict(self,raw_features,batch_size=128):
        before=digest(self.computational_state());self._fixed()
        with torch.inference_mode():
            output=torch.cat([self.model(raw_features[s:s+batch_size].to(self.device)).cpu()
                              for s in range(0,len(raw_features),batch_size)],0)
        self._fixed();require(digest(self.computational_state())==before,'Prediction zero mutation/everyRNG')
        return output

    def fit_statistics(self):
        before=digest(self.computational_state());p=self.predict(self.fit_x)
        wmape=(p.double()-self.fit_y.cpu().double()).abs().sum(0)/self.fit_y.cpu().double().sum(0)
        values=[]
        for s in range(0,len(self.fit_x),128):
            z,c=self.model.chart(self.fit_x[s:s+128],input_grad=True)
            pred,g,theta,log_ratio=self.model.components(z,c)
            matching,zero,jac=coefficient_penalties(z,theta,g,create_graph=False)
            values.append((len(z),float(matching),float(zero),float(theta.double().square().mean()),
                float(jac.double().square().mean()),float(((log_ratio<=-6)|(log_ratio>=6)).double().mean())))
        require(digest(self.computational_state())==before,'FIT diagnostics no parameter/RNG mutation')
        mean=lambda i:sum(v[0]*v[i] for v in values)/len(self.fit_x)
        return dict(FIT_only_WMAPE=wmape.tolist(),FIT_only_joint_score=100*(1-float(wmape.mean())),
            R_match=mean(1),R_zero=mean(2),theta_RMS=mean(3)**.5,preclip_log_Jacobian_RMS=mean(4)**.5,
            physical_log_clip_fraction=mean(5),updates=self.step)


class SavedDecoder:
    """Saved-state-only decoder: never calibrates or receives labels."""
    def __init__(self,snapshot,device,source_dir,binding):
        from candidate_contract import source_hashes,PROPOSAL_SHA
        require(snapshot['schema']=='coefficient_complete_checkpoint_v1','Saved decoder schema')
        require(digest({k:v for k,v in snapshot.items() if k!='complete_state_sha256'})==snapshot['complete_state_sha256'],'Saved digest')
        immutable=snapshot['immutable']
        require(immutable['proposal']==PROPOSAL_SHA and immutable['source_hashes']==source_hashes(source_dir),'Decoder current source/proposal')
        for k in ('scope_id','scope_kind','arm'):require(binding[k]==immutable[k],'Decoder exact role '+k)
        self.device=torch.device(device);require(snapshot['runtime']==runtime_identity(self.device),'Decoder same runtime/device')
        c=snapshot['computational_state'];state=c['model']
        stats={k:state[k] for k in ('mean','scale','constant','units','log_base')}
        self.model=CoefficientModel(statistics=stats).to(self.device);self.model.load_state_dict(state,strict=True)
        self.optimizer=make_optimizer(self.model);self.optimizer.load_state_dict(c['optimizer'])
        validate_optimizer(self.model,self.optimizer,c['step'])
        self.row_generator=torch.Generator(device='cpu');self.row_generator.set_state(c['row_generator'])
        require(digest(self.row_generator.get_state())==digest(c['row_generator']),'Saved row generator valid/exact')
        require(c['counts']==dict(updates=c['step'],FIT_row_exposures=128*c['step'],
            input_derivative_calls=2*c['step'],parameter_backward_calls=c['step']),'Saved complete work counters')
        restore_rng(c['RNG'],self.device)
        self.saved=cpu_tree(c);self.statistics_digest=snapshot['statistics_digest']
        require(digest(self.model.statistic_state())==self.statistics_digest,'Saved FIT statistics exact')
        require(digest(cpu_tree(self.optimizer.state_dict()))==digest(c['optimizer']),'Saved moments exact decode')

    def predict(self,raw_features,batch_size=128):
        before=digest(dict(model=cpu_tree(self.model.state_dict()),optimizer=cpu_tree(self.optimizer.state_dict()),RNG=rng_state()))
        with torch.inference_mode():
            p=torch.cat([self.model(raw_features[s:s+batch_size].to(self.device)).cpu()
                         for s in range(0,len(raw_features),batch_size)],0)
        after=digest(dict(model=cpu_tree(self.model.state_dict()),optimizer=cpu_tree(self.optimizer.state_dict()),RNG=rng_state()))
        require(before==after and digest(self.model.statistic_state())==self.statistics_digest,'Decoder no state/RNG changes')
        return p
