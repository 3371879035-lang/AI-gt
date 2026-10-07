"""Complete-state FIT-only training. No query features enter an update."""
from __future__ import annotations
import copy
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from .model import CONFIG, NCAMetric, MiniEnsemble, literal_neighbors
from .packet_contract import (METHODS, require, validate_packet, training_projection,
                              cpu_tree, tree_hash)

def configure(threads=2):
    require(type(threads) is int and 1<=threads<=2,'At most two CPU threads')
    torch.set_num_threads(threads)
    try: torch.set_num_interop_threads(1)
    except RuntimeError:
        require(torch.get_num_interop_threads()==1,'Interop thread limit')
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False

class FreshTraining:
    def __init__(self,packet,method,*,seed,device='cpu',packet_sha256,source_hashes,resume=None,job_binding=None):
        validate_packet(packet)
        require(method in METHODS and type(seed) is int,'Frozen method/seed')
        require(device in ('cpu','cuda:0'),'Explicit CPU engineering or CUDA0')
        self.p=copy.deepcopy(packet); self.method=method; self.seed=seed
        self.device=torch.device(device); self.packet_sha256=packet_sha256
        self.source_hashes=copy.deepcopy(source_hashes); self.job_binding=copy.deepcopy(job_binding or {})
        self.training_projection_sha256=tree_hash(training_projection(packet))
        self.x=packet['fit_x22'].to(self.device,dtype=torch.float32)
        self.y=packet['fit_y_physical'].to(self.device)
        self.units=self.y.mean(0)
        self.preprocessing={'units':cpu_tree(self.units),
                            'input_transforms':copy.deepcopy(packet['transforms']),
                            'FIT_only':True,'FIT_projection_sha256':self.training_projection_sha256}
        torch.manual_seed(seed)
        if self.device.type=='cuda': torch.cuda.manual_seed(seed)
        self.net=(MiniEnsemble(self.x,self.y,self.units) if method=='tabm_mini_deepen' else NCAMetric()).to(self.device)
        self.initial_parameter_sha256=tree_hash(self.net.state_dict())
        self.optimizer=torch.optim.AdamW(self.net.parameters(),lr=.001,weight_decay=.0001,foreach=False,fused=False)
        self.rows_rng=np.random.default_rng(seed+101); self.support_rng=np.random.default_rng(seed+211)
        self.steps=0; self.trace=[]
        self.config=copy.deepcopy(CONFIG)
        self.config.update(method=method,support_fraction=.5 if method=='nca_sns50' else 1.)
        if resume is not None: self.load_state(resume)

    def update(self):
        self.net.train()
        q=self.rows_rng.choice(len(self.x),size=min(128,len(self.x)-1),replace=False)
        q=torch.as_tensor(q,device=self.device,dtype=torch.long)
        self.optimizer.zero_grad(set_to_none=True)
        if self.method=='tabm_mini_deepen':
            pred=self.net.member_predictions(self.x[q],self.units)
            loss=((pred-self.y[q,None])/self.units).abs().mean()
            effective_support=None
            support_candidates=0
        else:
            # BOTH treatments encode identical whole-FIT feature populations.
            keys=self.net.encode(self.x)
            if self.method=='nca_sns50':
                sampled=self.support_rng.choice(len(self.x),size=max(2,len(self.x)//2),replace=False)
                s=np.union1d(sampled,q.detach().cpu().numpy())
            else: s=np.arange(len(self.x))
            s=torch.as_tensor(s,device=self.device,dtype=torch.long)
            allowed=q[:,None]!=s[None]
            pred,w=literal_neighbors(keys[q],keys[s],self.y[s],allowed)
            loss=((pred-self.y[q])/self.units).abs().mean()
            effective_support=float((1/w.square().sum(1)).detach().mean())
            support_candidates=len(s)
        require(bool(torch.isfinite(loss)),'Finite FIT objective')
        loss.backward()
        require(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in self.net.parameters()),'Finite gradients')
        active=sum(p.numel() for p in self.net.parameters() if p.grad is not None)
        grad_norm=torch.nn.utils.clip_grad_norm_(self.net.parameters(),5.,error_if_nonfinite=True)
        self.optimizer.step(); self.steps+=1
        self.optimizer.zero_grad(set_to_none=True)
        row={'step':self.steps,'FIT_risk':float(loss.detach()),'preclip_gradient_norm':float(grad_norm),
             'active_gradient_parameters':active,'effective_support':effective_support,
             'support_candidates':support_candidates,'query_batch_size':len(q),
             'FIT_only':True,'query_features_or_labels_used_in_update':False}
        self.trace.append(row)
        return row

    def predict(self,x22=None,ids=None,chunk=64):
        a=self.p['query_x22'] if x22 is None else x22
        require(torch.is_tensor(a) and a.ndim==2 and a.shape[1]==22 and bool(torch.isfinite(a).all()),'Query feature shape')
        require(bool(((a[:,21]==0)|(a[:,21]==1)).all()),'Query nominal category')
        require(type(chunk) is int and chunk>0,'Inference chunk')
        modes={n:m.training for n,m in self.net.named_modules()}
        self.net.eval(); out=[]
        try:
            with torch.no_grad():
                support_keys=None if self.method=='tabm_mini_deepen' else self.net.encode(self.x)
                for start in range(0,len(a),chunk):
                    xx=a[start:start+chunk].to(self.device,dtype=torch.float32)
                    if self.method=='tabm_mini_deepen':
                        pp=self.net.member_predictions(xx,self.units).mean(1)
                    else:
                        keys=self.net.encode(xx)
                        allowed=torch.ones((len(xx),len(self.x)),dtype=torch.bool,device=self.device)
                        if ids is not None:
                            qids=ids[start:start+chunk]
                            allowed=torch.as_tensor([[q!=s for s in self.p['fit_ids']] for q in qids],device=self.device)
                        pp,_=literal_neighbors(keys,support_keys,self.y,allowed)
                    out.append(pp.detach().cpu())
        finally:
            for name,module in self.net.named_modules(): module.training=modes[name]
        result=torch.cat(out) if out else torch.empty((0,2),dtype=torch.float64)
        require(bool(torch.isfinite(result).all()) and bool((result>0).all()),'Finite positive prediction')
        return result

    def state(self):
        return cpu_tree({'schema':'model_dream_complete_training_v1','method':self.method,'seed':self.seed,
                         'steps':self.steps,'config':self.config,'source_hashes':self.source_hashes,
                         'packet_sha256':self.packet_sha256,'training_projection_sha256':self.training_projection_sha256,
                         'initial_parameter_sha256':self.initial_parameter_sha256,'model':self.net.state_dict(),
                         'optimizer':self.optimizer.state_dict(),'rows_rng':self.rows_rng.bit_generator.state,
                         'support_rng':self.support_rng.bit_generator.state,'torch_cpu_rng':torch.get_rng_state(),
                         'torch_cuda_rng':[torch.cuda.get_rng_state(0)] if self.device.type=='cuda' else [],
                         'module_training_modes':{n:m.training for n,m in self.net.named_modules()},
                         'trace':self.trace,'preprocessing':self.preprocessing,'job_binding':self.job_binding})

    def load_state(self,s):
        template=self.state()
        require(set(s)==set(template) and s['schema']==template['schema'],'Complete restore schema')
        for k in ('method','seed','config','source_hashes','packet_sha256','training_projection_sha256',
                  'initial_parameter_sha256','preprocessing','job_binding'):
            require(tree_hash(s[k])==tree_hash(template[k]),'Restore immutable binding '+k)
        require(type(s['steps']) is int and 0<=s['steps']<=20000 and len(s['trace'])==s['steps'],'Restore exact prefix')
        self.net.load_state_dict(s['model'],strict=True); self.optimizer.load_state_dict(s['optimizer'])
        self.rows_rng.bit_generator.state=copy.deepcopy(s['rows_rng'])
        self.support_rng.bit_generator.state=copy.deepcopy(s['support_rng'])
        torch.set_rng_state(s['torch_cpu_rng'])
        if self.device.type=='cuda':
            require(len(s['torch_cuda_rng'])==1,'Only CUDA0 RNG belongs to this worker')
            torch.cuda.set_rng_state(s['torch_cuda_rng'][0],device=0)
        else: require(not s['torch_cuda_rng'],'CUDA state needs CUDA restore')
        require(set(s['module_training_modes'])=={n for n,_ in self.net.named_modules()},'Restore every module mode')
        for n,m in self.net.named_modules(): m.training=s['module_training_modes'][n]
        self.steps=s['steps']; self.trace=copy.deepcopy(s['trace'])
        ages=[int(v['step'].item()) for v in self.optimizer.state.values() if 'step' in v]
        require(not ages if self.steps==0 else bool(ages) and all(v==self.steps for v in ages),'Actual AdamW age')
