"""FIT-only field decomposition with sparse two-field Attention interactions.

Inspired by NAM and FT-Transformer; independent implementation. Pair modules
never see a third field. No global MLP, teacher prediction or external weights.
"""
import os
for _name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='1'
import copy
import itertools
import math
import numpy as np
import torch
from torch import nn
torch.set_num_threads(1)


def metric(y,p):
    w=np.abs(np.asarray(y)-np.asarray(p)).sum(0)/np.abs(y).sum(0)
    return dict(wmape_iron=float(w[0]),wmape_time=float(w[1]),score=float(100-50*w.sum()))


class FieldRepresentation:
    def fit(self,x,y,cfg):
        self.center=x.mean(0);self.scale=np.maximum(x.std(0),1e-6);self.units=y.mean(0)
        z=self.standard(x)
        self.knots=np.quantile(z,np.linspace(.03,.97,8),axis=0).T
        self.bandwidth=np.maximum(np.median(np.diff(self.knots,axis=1),axis=1)*1.5,.15)
        logs=np.log(y/self.units);self.coupling=0.
        if cfg.get('coords','independent')=='joint':
            t=logs[:,1]-logs[:,1].mean();i=logs[:,0]-logs[:,0].mean()
            self.coupling=float(np.clip(t@i/max(t@t,1e-12),-1,2))
        latent=np.column_stack((logs[:,0]-self.coupling*logs[:,1],logs[:,1]))
        self.latent_offset=latent.mean(0)
        b=self.basis(x);self.basis_mean=b.mean(0);b=b-self.basis_mean
        a=b.reshape(len(x),-1)
        # An additive FIT starting function; the full graph is not selected by queries.
        self.coef=np.linalg.solve(a.T@a+.5*np.eye(a.shape[1]),a.T@(latent-self.latent_offset))
        residual=latent-self.latent_offset-a@self.coef
        all_pairs=np.array(list(itertools.combinations(range(x.shape[1]),2)),int)
        # Test simple bounded products, squares and contrast terms. This selects
        # edges only; each selected edge subsequently learns a non-polynomial
        # two-field Attention function.
        u=np.tanh(z); scores=[]
        for i,j in all_pairs:
            f=np.column_stack((u[:,i]*u[:,j],u[:,i]**2*u[:,j],u[:,i]*u[:,j]**2))
            f=f-f.mean(0);f=f/np.maximum(f.std(0),.03)
            scores.append(np.max(np.abs(f.T@residual),axis=0)/len(x))
        scores=np.asarray(scores)
        if cfg.get('graph','shared')=='target':
            heads=[np.argsort(scores[:,k])[-6:] for k in range(2)]
            indices=sorted(set(heads[0])|set(heads[1]))
            self.pairs=all_pairs[indices]
            self.pair_mask=np.array([[float(q in heads[k]) for k in range(2)] for q in indices])
        else:
            indices=np.argsort(scores.mean(1))[-12:]
            self.pairs=all_pairs[indices];self.pair_mask=np.ones((len(indices),2))
        return self

    def standard(self,x):
        return np.clip((np.asarray(x)-self.center)/self.scale,-8,8)

    def basis(self,x):
        z=self.standard(x)
        b=np.exp(-.5*((z[:,:,None]-self.knots[None])/self.bandwidth[None,:,None])**2)
        return b

    def transform(self,x):
        return (self.basis(x)-self.basis_mean).astype(np.float32)


class StructuredNet(nn.Module):
    def __init__(self,rep,cfg):
        super().__init__();self.kind=cfg.get('kind','sparse_pair');self.fields=len(rep.center)
        width=int(cfg.get('width',16));self.width=width
        self.main=nn.Parameter(torch.tensor(rep.coef.reshape(self.fields,8,2),dtype=torch.float32))
        self.offset=nn.Parameter(torch.tensor(rep.latent_offset,dtype=torch.float32))
        # Per-field nonlinear NAM correction never mixes separate fields.
        self.field_projection=nn.Parameter(torch.randn(self.fields,8,width)*.1)
        self.field_bias=nn.Parameter(torch.zeros(self.fields,width))
        self.field_head=nn.Parameter(torch.zeros(self.fields,width,2))
        self.identity=nn.Parameter(torch.randn(self.fields,width)*.05)
        if self.kind!='additive':
            self.attention=nn.MultiheadAttention(width,2,batch_first=True,dropout=0.)
            self.norm=nn.LayerNorm(width)
            self.ff=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,width))
            self.output=nn.Linear(width,2)
            with torch.no_grad():self.output.weight.zero_();self.output.bias.zero_()
        self.register_buffer('pairs',torch.tensor(rep.pairs,dtype=torch.long))
        self.register_buffer('pair_mask',torch.tensor(rep.pair_mask,dtype=torch.float32))
        self.register_buffer('units',torch.tensor(rep.units,dtype=torch.float32))
        self.coupling=rep.coupling

    def field_terms(self,b):
        h=torch.tanh(torch.einsum('nfi,fid->nfd',b,self.field_projection)+self.field_bias)
        terms=torch.einsum('nfi,fik->nfk',b,self.main)+torch.einsum('nfd,fdk->nfk',h,self.field_head)
        return terms,h

    def _interact(self,tokens):
        mixed,_=self.attention(tokens,tokens,tokens,need_weights=False)
        h=self.norm(tokens+mixed);h=h+self.ff(h)
        return self.output(h.mean(1))

    def latent(self,b):
        terms,h=self.field_terms(b);pred=terms.sum(1)+self.offset
        if self.kind=='additive':return pred,terms,None
        token=h+self.identity[None]
        if self.kind=='global_ft':
            interaction=self._interact(token)
        else:
            n=len(b);edges=token[:,self.pairs]  # (n, edge, two fields, width)
            pair_values=self._interact(edges.reshape(-1,2,self.width)).reshape(n,-1,2)
            interaction=(pair_values*self.pair_mask[None]).sum(1)/math.sqrt(len(self.pairs))
        return pred+interaction,terms,interaction

    def forward(self,b):
        latent,terms,interaction=self.latent(b)
        logs=torch.stack((latent[:,0]+self.coupling*latent[:,1],latent[:,1]),-1)
        return torch.exp(logs.clamp(-6,6))*self.units,terms,interaction


class FieldModel:
    def __init__(self,cfg):self.cfg=dict(cfg)

    def fit(self,x,y,selection=None,fixed=None,seed=0):
        torch.set_num_threads(1);torch.manual_seed(int(seed));rng=np.random.default_rng(int(seed))
        x,y=np.asarray(x,np.float64),np.asarray(y,np.float64)
        if x.ndim!=2 or x.shape[1]!=22 or y.shape!=(len(x),2) or len(x)<3:
            raise ValueError('Expected FIT [n,22] and positive targets [n,2]')
        if not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(y<=0):raise ValueError('Invalid FIT')
        self.rep=FieldRepresentation().fit(x,y,self.cfg);self.net=StructuredNet(self.rep,self.cfg)
        b=torch.tensor(self.rep.transform(x));target=torch.tensor(y,dtype=torch.float32)
        evaluation=None if fixed is not None else selection
        if evaluation is not None:
            sx,sy=map(np.asarray,evaluation)
            if sy.shape!=(len(sx),2) or not np.isfinite(sx).all() or not np.isfinite(sy).all() or np.any(sy<=0):raise ValueError('Invalid selection')
            query_b=torch.tensor(self.rep.transform(sx))
        epochs=int(fixed) if fixed is not None else int(self.cfg.get('max_steps',120))
        if not 0<=epochs<=400:raise ValueError('Epochs outside bounded contract')
        optimizer=torch.optim.AdamW(self.net.parameters(),lr=.002,weight_decay=.003)
        curves=[];best=-np.inf;best_state=None;chosen=epochs
        def checkpoint(step):
            nonlocal best,best_state,chosen
            self.net.eval()
            with torch.inference_mode():
                p,terms,inter=self.net(b)
                row=dict(step=step,training=metric(y,p.numpy()),selection=None,
                         field_term_energy=float(terms.square().mean()),
                         interaction_energy=0. if inter is None else float(inter.square().mean()))
                if evaluation is not None:
                    row['selection']=metric(sy,self.net(query_b)[0].numpy())
                    row['train_selection_score_gap']=row['training']['score']-row['selection']['score']
                    if row['selection']['score']>best:best=row['selection']['score'];chosen=step;best_state=copy.deepcopy(self.net.state_dict())
                curves.append(row)
        checkpoint(0)
        for step in range(1,epochs+1):
            self.net.train()
            for ids in np.array_split(rng.permutation(len(x)),max(1,math.ceil(len(x)/128))):
                p,terms,inter=self.net(b[ids]);error=(p-target[ids])/self.net.units
                loss=(torch.sqrt(error.square()+.003**2)-.003).mean()
                loss=loss+.001*terms.square().mean()
                if inter is not None:loss=loss+.003*inter.square().mean()
                optimizer.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(self.net.parameters(),3.);optimizer.step()
            if step%5==0 or step==epochs:checkpoint(step)
        if best_state is not None:self.net.load_state_dict(best_state)
        self.net.eval();self.steps=int(chosen)
        self.history=dict(steps=self.steps,curves=curves,parameters=sum(p.numel() for p in self.net.parameters()),
                          fit_pairs=self.rep.pairs.tolist(),pair_target_mask=self.rep.pair_mask.tolist(),
                          graph_fitted_only_on_fit=True,selection_labels_enter_optimizer=False,
                          fixed_ignores_selection=fixed is not None,latent_structural_interaction_order=2 if self.net.kind=='sparse_pair' else None,
                          coupling=self.rep.coupling)
        return self.history

    def predict(self,x):
        self.net.eval();b=torch.tensor(self.rep.transform(np.asarray(x)))
        with torch.inference_mode():p=self.net(b)[0].numpy().astype(np.float64)
        if p.shape!=(len(x),2) or not np.isfinite(p).all() or np.any(p<=0):raise FloatingPointError('Invalid prediction')
        return p


def create(cfg):return FieldModel(cfg)


def suggested_configs():
    common=dict(width=16,max_steps=120)
    return [dict(common,id='S_additive_control',kind='additive'),
            dict(common,id='S_global_ft_control',kind='global_ft'),
            dict(common,id='S_shared_sparse_pair',kind='sparse_pair',graph='shared'),
            dict(common,id='S_target_sparse_pair',kind='sparse_pair',graph='target'),
            dict(common,id='S_joint_target_sparse_pair',kind='sparse_pair',graph='target',coords='joint')]


def recommended_configs():
    # A finite four-arm batch: retain actual additive/global controls, isolate
    # sparse target graphs, then alter the two-target coordinate with that graph.
    variants=suggested_configs()
    return [variants[0],variants[1],variants[3],variants[4]]
