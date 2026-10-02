"""Own-FIT T2 expert-state surgery, not external pretraining or a scalar head.

The caller supplies a source/data audited capsule of seven lawful own-FIT
experts. This module never searches for files or accepts query labels in refit.
"""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
import copy
import hashlib
import numpy as np
import torch
from torch import nn
from honest_model import metric

FEATURES=['air_volume','cold_air_press','hot_air_press','oxygen','hot_air_temp','coal_rate','humidity','gas_rate','furnace_top_press','upper_press_diff','lower_press_diff','total_press_diff','air_press_ratio','furnace_top_temp_avg','air_speed','furnace_throat_temp','pig','all_quality','consumption','fuel_rate','coke_rate','spout_no']
SEEDS=[260927,260928,260931,260932,260933,260934]
torch.set_num_threads(1)


class FieldExpert(nn.Module):
    def __init__(self,checkpoint,kind='continue'):
        super().__init__()
        p=checkpoint['recipe'];s=checkpoint['state_dict']
        if p['backbone']!='additive' or p['interaction_kind']!='product_augmented' or p['mode']!='median_mae':
            raise ValueError('Expected actual product-augmented scalar median expert')
        if checkpoint['cols']!=[1] or kind not in ('continue','expand','hidden_block'):
            raise ValueError('Wrong expert target/topology')
        self.kind=kind;self.width=int(p['width']);self.depth=int(p['depth'])
        self.input_names=list(p['input_features']);self.columns=[FEATURES.index(n) for n in self.input_names]
        self.pairs=[(self.input_names.index(a),self.input_names.index(b)) for a,b in p['pair_names']]
        self.channels=len(self.input_names)+len(self.pairs)
        self.center=np.asarray(checkpoint['center'],float).copy();self.scale=np.asarray(checkpoint['scale'],float).copy()
        self.params=nn.ParameterDict({k.replace('.','__'):nn.Parameter(v.clone()) for k,v in s.items() if k!='log_center'})
        self.register_buffer('log_center',s['log_center'].clone())
        c,w=self.channels,self.width
        if kind=='expand':
            # Retain the original arithmetic path. A new equally wide field
            # state and cross-state routing change the representational space.
            self.fresh_input=nn.Parameter(torch.randn(c,w)*.15)
            self.fresh_bias=nn.Parameter(torch.zeros(c,w))
            self.fresh_weights=nn.ParameterList([nn.Parameter(torch.randn(c,w,w)/np.sqrt(w)) for _ in range(self.depth-1)])
            self.fresh_biases=nn.ParameterList([nn.Parameter(torch.zeros(c,w)) for _ in range(self.depth-1)])
            self.old_to_fresh=nn.ParameterList([nn.Parameter(torch.zeros(c,w,w)) for _ in range(self.depth-1)])
            self.fresh_to_old=nn.ParameterList([nn.Parameter(torch.zeros(c,w,w)) for _ in range(self.depth-1)])
            self.fresh_head=nn.Parameter(torch.zeros(c,w,1))
        elif kind=='hidden_block':
            self.block_in=nn.Parameter(torch.randn(c,w,w)/np.sqrt(w))
            self.block_bias=nn.Parameter(torch.zeros(c,w))
            self.block_out=nn.Parameter(torch.zeros(c,w,w))
            self.block_out_bias=nn.Parameter(torch.zeros(c,w))

    def par(self,name):return self.params[name.replace('.','__')]

    def encode(self,raw):
        return torch.tensor((np.asarray(raw,float)[:,self.columns]-self.center)/self.scale,dtype=torch.float32)

    def forward(self,x):
        a=torch.cat([x]+[(x[:,i]*x[:,j])[:,None] for i,j in self.pairs],dim=1)
        h=torch.nn.functional.gelu(a[:,:,None]*self.par('backbone.input_weight')+self.par('backbone.input_bias'))
        pair_x=torch.stack([x[:,[i,j]] for i,j in self.pairs],dim=1)
        products=torch.stack([x[:,i]*x[:,j] for i,j in self.pairs],dim=1)
        ph=torch.nn.functional.gelu(products[:,:,None]*self.par('backbone.input_weight')[len(self.input_names):]+self.par('backbone.input_bias')[len(self.input_names):]+torch.einsum('bpi,piw->bpw',pair_x,self.par('backbone.coordinate_weight')))
        h=torch.cat([h[:,:len(self.input_names)],ph],dim=1)
        if self.kind=='expand':fresh=torch.nn.functional.gelu(a[:,:,None]*self.fresh_input+self.fresh_bias)
        for layer in range(self.depth-1):
            original=torch.einsum('bfh,fhk->bfk',h,self.par(f'backbone.weights.{layer}'))+self.par(f'backbone.biases.{layer}')
            if self.kind=='expand':
                next_fresh=torch.nn.functional.gelu(torch.einsum('bfh,fhk->bfk',fresh,self.fresh_weights[layer])+self.fresh_biases[layer]+torch.einsum('bfh,fhk->bfk',h,self.old_to_fresh[layer]))
                original=original+torch.einsum('bfh,fhk->bfk',fresh,self.fresh_to_old[layer])
                fresh=next_fresh
            h=torch.nn.functional.gelu(original)
        if self.kind=='hidden_block':
            hidden=torch.nn.functional.gelu(torch.einsum('bfh,fhk->bfk',h,self.block_in)+self.block_bias)
            h=h+torch.einsum('bfh,fhk->bfk',hidden,self.block_out)+self.block_out_bias
        median=torch.einsum('bfh,fho->bo',h,self.par('median_head.weight'))/np.sqrt(self.channels)+self.par('median_head.bias')
        if self.kind=='expand':median=median+torch.einsum('bfh,fho->bo',fresh,self.fresh_head)/np.sqrt(self.channels)
        return torch.exp(torch.clamp(self.log_center+median,-25,25))[:,0]

    def new_state_norm(self):
        if self.kind=='continue':return 0.
        names=('fresh_to_old','old_to_fresh','fresh_head') if self.kind=='expand' else ('block_out','block_out_bias')
        return float(np.sqrt(sum(float(p.detach().square().sum()) for n,p in self.named_parameters() if n.startswith(names))))


class WarmT2:
    def __init__(self,cfg):
        self.cfg=dict(cfg);self.kind=cfg['kind']
        if self.kind not in ('continue','expand','hidden_block'):raise ValueError('Unknown field surgery')

    def bind_context(self,path,digest):
        if hashlib.sha256(open(path,'rb').read()).hexdigest()!=digest:raise ValueError('Changed approved own-FIT capsule')
        self.bind_capsule(torch.load(path,map_location='cpu',weights_only=True))

    def bind_capsule(self,capsule):
        if set(capsule)!={'experts','parent_identity','audit_binding'} or len(capsule['experts'])!=7:
            raise ValueError('Strict label-free seven-expert capsule required')
        if capsule['audit_binding'].get('query_truth_present',True):raise ValueError('Capsule must exclude query truth')
        self.capsule=copy.deepcopy(capsule)

    @staticmethod
    def _x(x):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=25 or not np.isfinite(x).all() or np.any(x[:,22:24]<=0):
            raise ValueError('Expected raw22 + lawful T2 pair + unrounded Product intermediate')
        return x

    def _delta(self,encoded):
        learned=torch.stack([m(z) for m,z in zip(self.models,encoded)],dim=1).double()
        with torch.no_grad():original=torch.stack([m(z) for m,z in zip(self.references,encoded)],dim=1).double()
        return learned-original

    def _inference_delta(self,x):
        result=[]
        with torch.no_grad():
            for start in range(0,len(x),256):
                raw=x[start:start+256,:22]
                result.append(self._delta([m.encode(raw) for m in self.models]).numpy())
        return np.concatenate(result)

    def _predict(self,x,steps):
        x=self._x(x);p=x[:,22:24].copy()
        if steps:
            d=self._inference_delta(x)
            # Reproduce the actual seven-network rounded Product/baseline
            # recovery formula, never replace it by a six-expert mean.
            rounded=lambda a:np.array([float(f'{v:.10f}') for v in a])
            product_shift=rounded(x[:,24]+.25*d[:,6]+.25*d[:,1])-rounded(x[:,24])
            p[:,1]+=product_shift-.25*(d[:,0]+d[:,1])+.5*d[:,:6].mean(1)
            p[:,1]=np.maximum(p[:,1],self.time_floor)
        if not np.isfinite(p).all() or np.any(p<=0):raise FloatingPointError('Invalid neural prediction')
        return p

    def fit(self,x,y,selection=None,fixed=None,seed=0):
        x=self._x(x);y=np.asarray(y,float)
        if y.shape!=(len(x),2) or not np.isfinite(y).all() or np.any(y<=0):raise ValueError('Invalid FIT targets')
        if not hasattr(self,'capsule'):raise ValueError('Approved own-FIT checkpoint binding required')
        maximum=int(self.cfg.get('max_steps',16) if fixed is None else fixed)
        if maximum<0 or maximum>16:raise ValueError('Finite16-epoch budget')
        active=None if fixed is not None else selection
        if active is not None:
            sx,sy=active;sx=self._x(sx);sy=np.asarray(sy,float)
            if sy.shape!=(len(sx),2) or not np.isfinite(sy).all() or np.any(sy<=0):raise ValueError('Invalid selection metric')
        torch.manual_seed(int(seed));torch.use_deterministic_algorithms(True)
        self.models=nn.ModuleList([FieldExpert(c,self.kind) for c in self.capsule['experts']])
        self.references=nn.ModuleList([FieldExpert(c,'continue') for c in self.capsule['experts']])
        for p in self.references.parameters():p.requires_grad_(False)
        self.time_floor=float(y[:,1].mean()*1e-5);self.chosen_steps=0
        encoded=[m.encode(x[:,:22]) for m in self.models]
        with torch.no_grad():initial=self._delta(encoded)
        if float(initial.abs().max())!=0:raise ValueError('New topology failed exact starting function equality')
        targets=torch.tensor(y[:,1],dtype=torch.float64);base=torch.tensor(x[:,23],dtype=torch.float64)
        units=float(y[:,1].mean())
        optimizer=torch.optim.AdamW(self.models.parameters(),lr=.0003,weight_decay=.003)
        order_rng=np.random.default_rng(int(seed));curves=[];chosen=maximum;best=-float('inf');saved=None
        def checkpoint(epoch):
            nonlocal best,chosen,saved
            p=self._predict(x,epoch)
            d=self._inference_delta(x)
            row=dict(step=epoch,training=metric(y,p),kind=self.kind,
                new_state_norm=sum(m.new_state_norm() for m in self.models),
                mean_expert_delta_RMS=float(np.sqrt(np.mean(d*d))),
                topology_changes_hidden_representation=self.kind!='continue',
                FIT_base_in_sample_own_FIT_not_OOF=True,
                exact_start_function_preserved=True,old_Iron_unchanged=True)
            if active is not None:
                row['selection']=metric(sy,self._predict(sx,epoch));row['train_selection_score_gap']=row['training']['score']-row['selection']['score']
                if row['selection']['score']>best:
                    best=row['selection']['score'];chosen=epoch;saved=copy.deepcopy(self.models.state_dict())
            curves.append(row)
        checkpoint(0)
        for epoch in range(1,maximum+1):
            order=order_rng.permutation(len(x))
            for start in range(0,len(x),256):
                ix=order[start:start+256]
                d=self._delta([z[ix] for z in encoded])
                # Differentiable version differs only by round10 (<1e-10).
                prediction=base[ix]+.25*d[:,6]-.25*d[:,0]+.5*d[:,:6].mean(1)
                loss=torch.mean(torch.abs(prediction-targets[ix]))/units
                optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(self.models.parameters(),1.)
                optimizer.step()
            if epoch in (2,4,8,12,16) or epoch==maximum:checkpoint(epoch)
        if saved is not None:self.models.load_state_dict(saved)
        self.chosen_steps=chosen
        return dict(steps=int(chosen),curves=curves,parameters=dict(
              trainable=sum(p.numel() for p in self.models.parameters()),
              frozen_reference=sum(p.numel() for p in self.references.parameters()),
              parent_identity=self.capsule['parent_identity'],private_fitted_states_not_public=True),
              fixed_ignores_selection=fixed is not None,query_truth_in_optimizer=False,
              no_external_weights=True,own_FIT_parent_supplied_by_caller=True)

    def predict(self,x):return self._predict(x,self.chosen_steps)


def create(cfg):return WarmT2(cfg)


def recommended_configs():
    return [dict(id='N_continue',method='warm_t2',kind='continue',max_steps=16),
            dict(id='N_field_expand',method='warm_t2',kind='expand',max_steps=16),
            dict(id='N_hidden_block',method='warm_t2',kind='hidden_block',max_steps=16)]
