"""Finite W/alpha operator-learning engine; FIT-only and query-blind.

This module deliberately contains no packet loader and no deployment/export path.
The caller must provide the admitted FIT packet and frozen config.  Supernet
weights are never accepted by the hard engine.
"""
from __future__ import annotations
import copy, hashlib, json, random
from typing import Mapping
import numpy as np
import torch
from state_tools import cpu_tree, digest, require, rng_state, restore_rng, runtime_identity, grad_norm
from mixed_operator import MixedOperatorSupernet, create_hard_model

SEARCH_SCHEMA = 'mixed_operator_search_complete_state_v1'
HARD_SCHEMA = 'mixed_operator_hard_complete_state_v2'

def seed_all(seed: int, device: torch.device):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device.type == 'cuda': torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)

def id_hash(ids):
    return hashlib.sha256(json.dumps(list(map(str, ids)), separators=(',', ':')).encode()).hexdigest()

def validate_fit(fit):
    required = {'raw22', 'targets', 'ids', 'feature_names'}
    require(required <= set(fit), 'FIT packet fields')
    x = torch.as_tensor(fit['raw22'], dtype=torch.float32)
    y = torch.as_tensor(fit['targets'], dtype=torch.float32)
    require(x.ndim == 2 and tuple(x.shape[1:]) == (22,), 'FIT raw22 shape')
    require(y.shape == (len(x), 2) and len(fit['ids']) == len(x), 'FIT targets shape')
    require(len(set(map(str, fit['ids']))) == len(x), 'FIT IDs unique')
    require(bool(torch.isfinite(x).all() and torch.isfinite(y).all() and (y > 0).all()), 'FIT finite positive')
    require(bool(((x[:, 21] == 0) | (x[:, 21] == 1)).all()), 'FIT spout 0/1')
    return x, y

def split_fit(fit, seed=742):
    x, _ = validate_fit(fit)
    require(seed == 742 and len(x) % 2 == 0, 'Frozen seed/even FIT')
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(x[:, 21].cpu().numpy() == c) for c in (0., 1.)]
    for g in groups: rng.shuffle(g)
    allocation = [len(g)//2 for g in groups]
    remaining = len(x)//2 - sum(allocation)
    for j, g in enumerate(groups):
        if remaining and len(g) % 2: allocation[j] += 1; remaining -= 1
    require(remaining == 0, 'Balanced category split')
    a = sorted(int(i) for g,n in zip(groups,allocation) for i in g[:n])
    b = sorted(int(i) for g,n in zip(groups,allocation) for i in g[n:])
    require(len(a)==len(b)==len(x)//2 and not set(a)&set(b), 'Disjoint exhaustive split')
    ids = list(map(str, fit['ids']))
    return {'seed': seed, 'A_indices': a, 'B_indices': b,
            'A_ids_sha256': id_hash([ids[i] for i in a]),
            'B_ids_sha256': id_hash([ids[i] for i in b]),
            'ordered_ids_sha256': id_hash(ids)}

def subset(fit, rows):
    rows = list(rows); x = torch.as_tensor(fit['raw22'])[rows].clone(); y = torch.as_tensor(fit['targets'])[rows].clone()
    return {'raw22': x, 'targets': y, 'ids': [str(fit['ids'][i]) for i in rows],
            'feature_names': list(fit['feature_names']), 'scope': fit.get('scope', 'unknown')}

def metric(y, p):
    e = (p.detach().double().cpu() - y.detach().double().cpu()).abs()
    w = e.sum(0) / y.detach().double().cpu().abs().sum(0)
    return {'wmape_iron': float(w[0]), 'wmape_time': float(w[1]),
            'local_score': float(100. - 50.*w.sum())}

def _validate_adam(opt, params, lr, betas, updates):
    require(len(opt.param_groups)==1, 'single Adam group')
    g = opt.param_groups[0]
    require(g['lr']==lr and tuple(g['betas'])==betas and g['weight_decay']==0., 'frozen Adam recipe')
    require(g.get('foreach') is False and g.get('fused') is False, 'plain deterministic Adam')
    require(len(g['params'])==len(params) and all(a is b for a,b in zip(g['params'],params)), 'exact params')
    for p in params:
        st = opt.state.get(p, {})
        if updates == 0: require(not st, 'empty optimizer at zero')
        else:
            require(set(st)=={'step','exp_avg','exp_avg_sq'} and float(st['step'])==updates, 'Adam age')

class OperatorSearchEngine:
    def __init__(self, fit, config, binding, arm='L', device='cpu', max_updates=500):
        require(arm in ('L','U') and int(config.get('seed',742))==742, 'L/U seed contract')
        require(max_updates >= 0 and int(max_updates)==max_updates, 'finite update cap')
        self.fit = copy.deepcopy(fit); self.config = copy.deepcopy(config); self.binding = copy.deepcopy(binding)
        self.arm = arm; self.seed = 742; self.device = torch.device(device); self.max_updates = int(max_updates)
        require(config.get('batch_A',128)==128 and config.get('batch_B',128)==128,
                'fixed batch128')
        require(float(config.get('lr_W',.001))==.001 and float(config.get('lr_alpha',.0003))==.0003,
                'fixed learning rates')
        self.warmup = int(config.get('warmup_W_only',50)); require(self.warmup==50, 'warmup50')
        seed_all(self.seed, self.device); self.split = split_fit(fit, self.seed)
        self.A, self.B = subset(fit,self.split['A_indices']), subset(fit,self.split['B_indices'])
        self.model = MixedOperatorSupernet(self.A, seed=self.seed).to(self.device).float()
        self.W = list(self.model.weight_parameters()); self.alpha = list(self.model.architecture_parameters())
        require(self.W and self.alpha and not set(map(id,self.W))&set(map(id,self.alpha)), 'disjoint W alpha')
        self.optW = torch.optim.Adam(self.W, lr=.001, betas=(.9,.999), weight_decay=0., foreach=False, fused=False)
        self.optA = torch.optim.Adam(self.alpha, lr=.0003, betas=(.5,.999), weight_decay=0., foreach=False, fused=False)
        self.xA = self.A['raw22'].to(self.device); self.yA = self.A['targets'].to(self.device)
        self.xB = self.B['raw22'].to(self.device); self.yB = self.B['targets'].to(self.device)
        self.units = self.model.fit_units; self.step=0; self.alpha_updates=0; self.B_evals=0
        self.samplerA=torch.Generator(device='cpu').manual_seed(742); self.samplerB=torch.Generator(device='cpu').manual_seed(743)
        self.runtime=runtime_identity(self.device); self.stats_digest=digest(dict(self.model.named_buffers()))
        self.immutable={'config':copy.deepcopy(config),'binding':copy.deepcopy(binding),'arm':arm,'split':copy.deepcopy(self.split),
                        'fit_ids_sha256':id_hash(fit['ids']),'A_features':digest(self.A['raw22']),'B_features':digest(self.B['raw22'])}
        self.initial_alpha=digest(self.alpha); self.validate()
    def validate(self):
        require(self.B_evals == max(0,self.step-self.warmup), 'B count')
        require(self.alpha_updates == (self.B_evals if self.arm=='L' else 0), 'alpha count')
        require(digest(dict(self.model.named_buffers()))==self.stats_digest, 'buffers immutable')
        _validate_adam(self.optW,self.W,.001,(.9,.999),self.step); _validate_adam(self.optA,self.alpha,.0003,(.5,.999),self.alpha_updates)
        if self.arm=='U': require(digest(self.alpha)==self.initial_alpha, 'U alpha unchanged')
    def state(self):
        return {'model':cpu_tree(self.model.state_dict()),'optW':cpu_tree(self.optW.state_dict()),'optA':cpu_tree(self.optA.state_dict()),
                'RNG':rng_state(),'samplerA':self.samplerA.get_state().clone(),'samplerB':self.samplerB.get_state().clone(),
                'step':self.step,'alpha_updates':self.alpha_updates,'B_evals':self.B_evals}
    def snapshot(self):
        self.validate(); s={'schema':SEARCH_SCHEMA,'immutable':copy.deepcopy(self.immutable),'runtime':copy.deepcopy(self.runtime),
                            'stats_digest':self.stats_digest,'state':self.state()}; s['sha256']=digest(s); return s
    def restore(self,snapshot,from_step):
        require(snapshot['schema']==SEARCH_SCHEMA and digest({k:v for k,v in snapshot.items() if k!='sha256'})==snapshot['sha256'],'snapshot digest')
        require(snapshot['immutable']==self.immutable and snapshot['runtime']==self.runtime and snapshot['stats_digest']==self.stats_digest,'immutable state')
        st=snapshot['state']; require(st['step']==from_step,'origin step')
        self.model.load_state_dict(st['model']); self.optW.load_state_dict(st['optW']); self.optA.load_state_dict(st['optA'])
        self.samplerA.set_state(st['samplerA']); self.samplerB.set_state(st['samplerB']); self.step=st['step']; self.alpha_updates=st['alpha_updates']; self.B_evals=st['B_evals']; restore_rng(st['RNG'],self.device); self.validate(); require(digest(self.state())==digest(st),'restore exact')
    def update(self):
        require(self.step < self.max_updates,'cap exhausted'); self.model.train(); alpha_event=None
        if self.step>=self.warmup:
            idx=torch.randint(len(self.xB),(128,),generator=self.samplerB); pred=self.model(self.xB[idx.to(self.device)],detach_alpha=False)
            loss=((pred-self.yB[idx.to(self.device)]).abs()/self.units).mean(); grads=torch.autograd.grad(loss,self.alpha)
            require(bool(torch.isfinite(loss)) and all(bool(torch.isfinite(g).all()) for g in grads),'finite alpha update')
            if self.arm=='L':
                self.optA.zero_grad(set_to_none=True)
                for p,g in zip(self.alpha,grads): p.grad=g.detach()
                self.optA.step(); self.alpha_updates += 1
            self.B_evals += 1; alpha_event={'applied':self.arm=='L','risk':float(loss.detach()),'grad_norm':float(sum(float(g.double().square().sum()) for g in grads)**.5)}
        idx=torch.randint(len(self.xA),(128,),generator=self.samplerA); self.optW.zero_grad(set_to_none=True)
        pred=self.model(self.xA[idx.to(self.device)],detach_alpha=True); loss=((pred-self.yA[idx.to(self.device)]).abs()/self.units).mean(); loss.backward()
        require(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in self.W),'finite W grads'); gn=grad_norm(self.W); torch.nn.utils.clip_grad_norm_(self.W,5.); self.optW.step(); self.step+=1; self.validate()
        return {'step':self.step,'A_risk':float(loss.detach()),'W_grad_norm':gn,'alpha_event':alpha_event}

    def evaluate(self):
        """Evaluate complete FIT A/B without changing computational state."""
        before = digest(self.state())
        was_training = self.model.training
        self.model.eval()
        with torch.inference_mode():
            p_a = self.model(self.xA, detach_alpha=False).detach().cpu()
            p_b = self.model(self.xB, detach_alpha=False).detach().cpu()
        out = {
            'A': metric(self.yA.cpu(), p_a),
            'B': metric(self.yB.cpu(), p_b),
            'A_prediction_sha256': digest(p_a),
            'B_prediction_sha256': digest(p_b),
            'alpha_sha256': digest(self.alpha),
            'alpha_entropy_mean': float((-(self.alpha[0].softmax(-1) * self.alpha[0].log_softmax(-1)).sum(-1)).mean().detach().cpu()),
        }
        if was_training:
            self.model.train()
        after = digest(self.state())
        require(after == before, 'search evaluation mutates complete state')
        out['state_sha256'] = after
        return out

class HardOperatorEngine:
    """Fresh hard-genotype optimizer; no supernet state is accepted."""
    def __init__(self, fit, genotype, config, binding, device='cpu', max_updates=500):
        x, y = validate_fit(fit); require(int(config.get('seed',742))==742,'seed742'); self.device=torch.device(device); self.max_updates=int(max_updates)
        seed_all(742,self.device); self.fit=copy.deepcopy(fit); self.genotype=copy.deepcopy(genotype); self.config=copy.deepcopy(config); self.binding=copy.deepcopy(binding)
        self.model=create_hard_model(fit,genotype).to(self.device).float(); self.W=list(self.model.parameters()); self.opt=torch.optim.Adam(self.W,lr=.001,betas=(.9,.999),weight_decay=0.,foreach=False,fused=False)
        self.x=torch.as_tensor(fit['raw22'],dtype=torch.float32,device=self.device); self.y=torch.as_tensor(fit['targets'],dtype=torch.float32,device=self.device); self.units=self.model.fit_units
        self.sampler=torch.Generator(device='cpu').manual_seed(742); self.step=0; self.runtime=runtime_identity(self.device); self.stats_digest=digest(dict(self.model.named_buffers()))
        self.immutable={'genotype':copy.deepcopy(self.genotype),'config':copy.deepcopy(self.config),'binding':copy.deepcopy(self.binding),
                        'fit_ids_sha256':id_hash(fit['ids']),'fit_features_digest':digest(torch.as_tensor(fit['raw22'])),
                        'fit_targets_digest':digest(torch.as_tensor(fit['targets']))}
        self.validate()
    def validate(self): _validate_adam(self.opt,self.W,.001,(.9,.999),self.step); require(digest(dict(self.model.named_buffers()))==self.stats_digest,'buffers immutable')
    def state(self): return {'model':cpu_tree(self.model.state_dict()),'opt':cpu_tree(self.opt.state_dict()),'RNG':rng_state(),'sampler':self.sampler.get_state().clone(),'step':self.step}
    def snapshot(self): self.validate(); s={'schema':HARD_SCHEMA,'genotype':copy.deepcopy(self.genotype),'immutable':copy.deepcopy(self.immutable),'runtime':copy.deepcopy(self.runtime),'stats_digest':self.stats_digest,'state':self.state()}; s['sha256']=digest(s); return s
    def restore(self,snapshot,from_step):
        require(snapshot['schema']==HARD_SCHEMA,'hard schema')
        require(digest({k:v for k,v in snapshot.items() if k!='sha256'})==snapshot['sha256'],'hard snapshot digest')
        require(snapshot['genotype']==self.genotype and snapshot['immutable']==self.immutable and snapshot['runtime']==self.runtime and snapshot['stats_digest']==self.stats_digest,'hard immutable state')
        st=snapshot['state']; require(st['step']==from_step,'hard origin')
        self.model.load_state_dict(st['model']); self.opt.load_state_dict(st['opt']); self.sampler.set_state(st['sampler'])
        self.step=st['step']; restore_rng(st['RNG'],self.device); self.validate(); require(digest(self.state())==digest(st),'hard restore exact')
    def update(self):
        require(self.step < self.max_updates,'hard cap exhausted'); idx=torch.randint(len(self.x),(128,),generator=self.sampler)
        self.opt.zero_grad(set_to_none=True); pred=self.model(self.x[idx.to(self.device)]); loss=((pred-self.y[idx.to(self.device)]).abs()/self.units).mean()
        require(bool(torch.isfinite(loss)),'finite hard loss'); loss.backward(); require(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in self.W),'finite hard grads')
        gn=grad_norm(self.W); torch.nn.utils.clip_grad_norm_(self.W,5.); self.opt.step(); self.step+=1; self.validate()
        return {'step':self.step,'FIT_risk':float(loss.detach()),'W_grad_norm':gn}
    def evaluate(self):
        before=digest(self.state()); self.model.eval()
        with torch.inference_mode(): p=self.model(self.x).detach().cpu()
        self.model.train(); out=metric(self.y.cpu(),p); require(digest(self.state())==before,'hard evaluation mutates state'); return out
