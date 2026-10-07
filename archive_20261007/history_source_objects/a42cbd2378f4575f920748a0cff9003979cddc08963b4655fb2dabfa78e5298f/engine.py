"""Device-aware continuation of the exact archived EpisodeTransformer.

Only the risk changes between arms. FIT-only units, original AdamW state, sampled
rows, support size, checkpoint step, fixed LR cycle and all parameter allocations
are paired. GPU backend arithmetic need not match an old CPU trajectory bytewise.
"""
import copy
import hashlib
import json
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import time
from pathlib import Path
import numpy as np
import torch
from episode_net import EpisodeTransformer, lr_at

def configure():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+'.partial')
    q.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(q,p)

def tensor_hash(d):
    h=hashlib.sha256()
    for n,v in sorted(d.items()):
        h.update(n.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def cpu_tree(x):
    if torch.is_tensor(x): return x.detach().cpu().clone()
    if isinstance(x,dict):return {k:cpu_tree(v) for k,v in x.items()}
    if isinstance(x,list):return [cpu_tree(v) for v in x]
    if isinstance(x,tuple):return tuple(cpu_tree(v) for v in x)
    return copy.deepcopy(x)

class Continuation:
    def __init__(self, packet, device='cuda', resume=None):
        self.p=packet;self.device=torch.device(device);self.config=packet['config']
        assert packet['query_truth_physically_absent']
        assert not set(packet['fit_ids'])&set(packet['query_ids'])
        self.net=EpisodeTransformer(23,self.config).to(self.device)
        self.net.load_state_dict(packet['model_state'])
        self.opt=torch.optim.AdamW(self.net.parameters(),lr=self.config['lr'],
            weight_decay=self.config['weight_decay'],foreach=False)
        # Optimizer.load_state_dict may retain the CPU scalar step tensor by
        # reference. Each continuation must own every state tensor, so a probe
        # or paired arm can never increment the immutable parent's step.
        self.opt.load_state_dict(copy.deepcopy(packet['optimizer_state']))
        self.rows=np.random.default_rng();self.rows.bit_generator.state=copy.deepcopy(packet['sampler_rows_rng'])
        self.features=np.random.default_rng();self.features.bit_generator.state=copy.deepcopy(packet['sampler_features_rng'])
        self.targets=np.random.default_rng();self.targets.bit_generator.state=copy.deepcopy(packet['sampler_targets_rng'])
        self.x=packet['x'].to(self.device);self.cat=packet['cat'].to(self.device)
        self.tasks=packet['tasks'].to(self.device)
        self.tm=packet['target_mean'].to(self.device);self.ts=packet['target_std'].to(self.device)
        self.unit=packet['fit_mean_y'].to(self.device)
        self.steps=0;self.trace=[]
        if resume:
            assert resume['input_packet_sha256']==packet['_input_sha256']
            self.net.load_state_dict(resume['model'])
            self.opt.load_state_dict(copy.deepcopy(resume['optimizer']))
            self.rows.bit_generator.state=copy.deepcopy(resume['rows_rng'])
            self.features.bit_generator.state=copy.deepcopy(resume['features_rng'])
            self.targets.bit_generator.state=copy.deepcopy(resume['targets_rng'])
            self.steps=resume['steps'];self.trace=copy.deepcopy(resume['trace'])
            torch.set_rng_state(resume['torch_cpu_rng'])
            if self.device.type=='cuda':torch.cuda.set_rng_state_all(resume['torch_cuda_rng'])
        else:
            torch.set_rng_state(packet['torch_rng'])
            if self.device.type=='cuda':torch.cuda.manual_seed_all(self.config['seed'])
        # AdamW's scalar step remains CPU for the explicit noncapturable backend.
        for state in self.opt.state.values():
            for k,v in state.items():
                if torch.is_tensor(v):state[k]=v.cpu() if k=='step' else v.to(self.device)
        # Historical optimizer groups may overwrite constructor defaults. Pin
        # the explicit backend on EVERY initial/resumed load, not only creation.
        for group in self.opt.param_groups:
            group['foreach']=False
            group['fused']=False
        self.net.eval()

    def episode(self, step=None):
        k=self.steps if step is None else step;c=self.config
        s=int(self.rows.choice(c['support_sizes']));q=c['query_size']
        ix=self.rows.choice(len(self.p['fit_ids']),s+q,replace=False)
        a,b=ix[:s],ix[s:]
        assert not set(self.p['fit_ids'][i] for i in a)&set(self.p['fit_ids'][i] for i in b)
        t=21+(k%2)
        visible=torch.ones((1,21),dtype=torch.bool,device=self.device)
        args=(self.x[a][None],self.cat[a][None],self.tasks[a,t][None],
              self.x[b][None],self.cat[b][None],visible,torch.tensor([t],device=self.device))
        return args,self.tasks[b,t][None],t,ix,s

    def objective(self,pred,target,t,risk):
        if risk=='log_mse':return (pred-target).square().mean()
        if risk!='physical_mae':raise ValueError('Unknown fixed mechanism')
        j=t-21
        # Same original-unit denominator for all episodes, learned only from FIT.
        yp=torch.exp(pred.double()*self.ts[j]+self.tm[j])
        yt=torch.exp(target.double()*self.ts[j]+self.tm[j])
        return ((yp-yt).abs()/self.unit[j]).mean()

    def update(self,risk):
        args,target,t,ix,s=self.episode()
        # One fixed 2000-update cycle, same inherited restart recipe for both risks.
        local=self.steps%2000;lr=lr_at(local,2000,self.config)
        for g in self.opt.param_groups:g['lr']=lr
        self.net.train();self.opt.zero_grad(set_to_none=True)
        pred=self.net(*args);loss=self.objective(pred,target,t,risk)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite objective')
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.net.parameters()):
            raise RuntimeError('Nonfinite gradient')
        gn=float(torch.nn.utils.clip_grad_norm_(self.net.parameters(),self.config['gradient_clip']))
        self.opt.step();self.steps+=1
        row=dict(step=self.steps,absolute_source_plus_new=self.p['source_step']+self.steps,
            target=t,risk=risk,loss=float(loss.detach()),lr=float(lr),preclip_gradient_norm=gn,
            support_rows=s,query_rows=self.config['query_size'],
            sampled_indices_sha256=hashlib.sha256(ix.astype(np.int64).tobytes()).hexdigest(),
            query_truth_absent=True)
        self.trace.append(row);return row

    def predict(self,chunk=None):
        self.net.eval();c=self.config;chunk=chunk or c['inference_chunk']
        qx=self.p['query_x'].to(self.device);qc=self.p['query_cat'].to(self.device)
        prediction=np.empty((len(qx),2),dtype=np.float64)
        with torch.no_grad():
            for j in range(2):
                values=[]
                for bank in self.p['banks']:
                    sup=bank[:c['support_bank_size']]
                    assert len(sup)==len(set(sup))
                    visible=torch.ones((1,21),dtype=torch.bool,device=self.device)
                    task=torch.tensor([21+j],device=self.device)
                    cache=self.net.prepare_context(self.x[sup][None],self.cat[sup][None],
                        self.tasks[sup,21+j][None],visible,task)
                    pieces=[]
                    for a in range(0,len(qx),chunk):
                        pieces.append(self.net.query_from_context(qx[a:a+chunk][None],qc[a:a+chunk][None],cache)[0].detach().cpu().numpy().astype(float))
                    values.append(np.concatenate(pieces))
                # Original cloud semantics: average normalized log predictions,
                # then exponentiate. No outer-selected mix or calibration.
                z=np.sum(np.stack(values)/len(values),axis=0)
                prediction[:,j]=np.exp(z*float(self.p['target_std'][j])+float(self.p['target_mean'][j]))
        if not np.isfinite(prediction).all() or (prediction<=0).any():raise RuntimeError('Invalid physical inference')
        return prediction

    def state(self):
        return dict(schema='GPU_episode_complete_state_v1',input_packet_sha256=self.p['_input_sha256'],
            steps=self.steps,model=cpu_tree(self.net.state_dict()),optimizer=cpu_tree(self.opt.state_dict()),
            rows_rng=copy.deepcopy(self.rows.bit_generator.state),features_rng=copy.deepcopy(self.features.bit_generator.state),
            targets_rng=copy.deepcopy(self.targets.bit_generator.state),torch_cpu_rng=torch.get_rng_state().clone(),
            torch_cuda_rng=[v.cpu().clone() for v in torch.cuda.get_rng_state_all()] if self.device.type=='cuda' else [],
            trace=copy.deepcopy(self.trace),model_sha256=tensor_hash(self.net.state_dict()),
            query_truth_physically_absent=True)

    def save(self,p):
        p=Path(p);tmp=p.with_name(p.name+'.partial');torch.save(self.state(),tmp);os.replace(tmp,p)
