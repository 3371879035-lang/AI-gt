"""Official-unit residual functions around a supplied lawful T2 baseline.

Input is [22 official features, OOF/current-FIT Iron mean, Time mean]. This
module has no file/network/teacher access. Caller owns baseline provenance.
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
from threadpoolctl import threadpool_limits
torch.set_num_threads(1)

# Explicit historical function-prior field supports, not newly discovered
# feature importance. The baseline itself is caller-supplied, never loaded.
IRON_FIELDS=[0,3,16,11,18,19,15,4,17,10,5,12,21]
TIME_FIELDS=[11,15,4,5,17,12,21,10,9,20]


def metric(y,p):
    w=np.abs(np.asarray(y)-np.asarray(p)).sum(0)/np.asarray(y).sum(0)
    return dict(wmape_iron=float(w[0]),wmape_time=float(w[1]),score=float(100.-50.*w.sum()))


def original_unit_objective(pred,target,epsilon):
    # Charbonnier approximates |error| but keeps its first derivative smooth.
    absolute=torch.sqrt((pred-target).square()+epsilon.square())-epsilon
    return .5*(absolute.sum(0)/target.sum(0)).sum()


class FunctionMap:
    def __init__(self,x,residual,fields,pairs=4):
        self.fields=list(fields)
        raw=np.asarray(x,float)[:,self.fields]
        self.center=raw.mean(0)
        self.scale=np.maximum(raw.std(0),1e-6)
        z=np.clip((raw-self.center)/self.scale,-8.,8.)
        self.knots=np.quantile(z,np.linspace(.06,.94,6),axis=0).T
        self.gamma=.6
        all_pairs=list(itertools.combinations(range(len(fields)),2))
        u=np.tanh(z)
        target=residual-residual.mean()
        ranked=[]
        for a,b in all_pairs:
            value=u[:,a]*u[:,b]
            value=value-value.mean()
            importance=abs(float(value@target))/max(float(np.linalg.norm(value)),1e-12)
            ranked.append((importance,a,b))
        # Stable tie order, FIT labels only. No inner selection influences it.
        ranked.sort(key=lambda row:(-row[0],row[1],row[2]))
        self.pairs=[(a,b) for _,a,b in ranked[:min(int(pairs),len(ranked))]]
        self.feature_mean=None
        values=self._uncentered(np.asarray(x,float))
        self.feature_mean=values.mean(0)
        self.main_size=6*len(fields)
        self.pair_size=36*len(self.pairs)
        self.size=values.shape[1]+1

    def _uncentered(self,x):
        z=np.clip((x[:,self.fields]-self.center)/self.scale,-8.,8.)
        b=1./np.sqrt(1.+self.gamma*(z[:,:,None]-self.knots[None])**2)
        parts=[b.reshape(len(x),-1)/math.sqrt(6.)]
        for a,c in self.pairs:
            parts.append((b[:,a,:,None]*b[:,c,None,:]).reshape(len(x),-1)/6.)
        return np.concatenate(parts,axis=1)

    def transform(self,x):
        centered=self._uncentered(np.asarray(x,float))-self.feature_mean
        return np.column_stack([centered,np.ones(len(x))])


class ResidualFunction(nn.Module):
    def __init__(self,maps,cfg):
        super().__init__()
        self.maps=maps
        self.mechanism=cfg.get('mechanism',cfg.get('method','independent'))
        self.coefficients=nn.ParameterList([nn.Parameter(torch.zeros(m.size,dtype=torch.float64)) for m in maps])

    def raw(self,phi):
        return torch.stack([f@c for f,c in zip(phi,self.coefficients)],1)

    def log_correction(self,phi):
        raw=self.raw(phi)
        if self.mechanism=='rate_time':
            # Head 0 is Time shape u; head 1 is rate-specific shape v.
            return torch.stack([raw[:,0]+raw[:,1],raw[:,0]],1)
        return raw

    def forward(self,phi,base):
        return base*torch.exp(self.log_correction(phi).clamp(-2.,2.))

    def regularization(self,phi):
        raw=self.raw(phi)
        penalty=raw.square().mean()
        for mapping,coef in zip(self.maps,self.coefficients):
            penalty=penalty+.001*coef.square().sum()
            if mapping.pair_size:
                pair=coef[mapping.main_size:mapping.main_size+mapping.pair_size]
                penalty=penalty+.002*pair.square().sum()
        return penalty


class Baseline:
    def __init__(self,cfg):
        self.cfg=dict(cfg)

    def fit(self,x,y,selection=None,fixed=None,seed=0):
        check_arrays(x,y)
        return dict(steps=0,curves=[dict(step=0,training=metric(y,self.predict(x)))],parameters=0,
                    baseline_source='caller_supplied_lawful_T2',fixed_ignores_selection=True)

    def predict(self,x):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=24 or not np.isfinite(x).all() or (x[:,-2:]<=0).any():
            raise ValueError('Need finite 22 features plus two positive T2 means')
        return x[:,-2:].copy()


def check_arrays(x,y):
    x,y=np.asarray(x,float),np.asarray(y,float)
    if x.ndim!=2 or x.shape[1]!=24 or y.shape!=(len(x),2) or len(x)<3:
        raise ValueError('Expected FIT x[n,24], y[n,2], n>=3')
    if not np.isfinite(x).all() or not np.isfinite(y).all() or (y<=0).any() or (x[:,-2:]<=0).any():
        raise ValueError('Nonfinite FIT or nonpositive targets/baseline')
    return x,y


class ResidualModel:
    def __init__(self,cfg):
        self.cfg=dict(cfg)
        self.mechanism=self.cfg.get('mechanism',self.cfg.get('method','independent'))
        if self.mechanism not in ('independent','rate_time'):
            raise ValueError('mechanism must be independent or rate_time')
        self.objective_kind=self.cfg.get('objective','original_l1')
        if self.objective_kind not in ('original_l1','latent_mse'):
            raise ValueError('objective must be original_l1 or latent_mse')

    def _phi(self,x):
        return [torch.tensor(m.transform(x[:,:22]),dtype=torch.float64) for m in self.maps]

    def fit(self,x,y,selection=None,fixed=None,seed=0):
        with threadpool_limits(limits=1):
            return self._fit(x,y,selection,fixed,seed)

    def _fit(self,x,y,selection,fixed,seed):
        x,y=check_arrays(x,y)
        steps=int(fixed if fixed is not None else self.cfg.get('max_steps',80))
        if not 0<=steps<=80:
            raise ValueError('Bounded residual loss budget is 0..80 steps')
        torch.manual_seed(int(seed))
        baseline=x[:,-2:]
        residual=np.log(y/baseline)
        if self.mechanism=='rate_time':
            targets=[residual[:,1],residual[:,0]-residual[:,1]]
            supports=[TIME_FIELDS,IRON_FIELDS]
        else:
            targets=[residual[:,0],residual[:,1]]
            supports=[IRON_FIELDS,TIME_FIELDS]
        self.maps=[FunctionMap(x[:,:22],t,fields,self.cfg.get('pairs',4)) for t,fields in zip(targets,supports)]
        self.net=ResidualFunction(self.maps,self.cfg)
        phi=self._phi(x)
        base=torch.tensor(baseline,dtype=torch.float64)
        target=torch.tensor(y,dtype=torch.float64)
        latent=torch.tensor(residual,dtype=torch.float64)
        self.epsilon=torch.tensor(.0005*y.mean(0),dtype=torch.float64)
        optimizer=torch.optim.Adam(self.net.parameters(),lr=.01)
        active_selection=None if fixed is not None else selection
        best=-np.inf
        state=None
        chosen=steps
        curves=[]

        def loss():
            if self.objective_kind=='original_l1':
                data=original_unit_objective(self.net(phi,base),target,self.epsilon)
            else:
                data=.5*(self.net.log_correction(phi)-latent).square().mean()
            return data+float(self.cfg.get('regularization',1.0))*self.net.regularization(phi),data

        for step in range(steps+1):
            if step:
                optimizer.zero_grad()
                objective,_=loss()
                if not torch.isfinite(objective):
                    raise FloatingPointError('Nonfinite residual loss')
                objective.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(),3.)
                optimizer.step()
            if step%2==0 or step==steps:
                with torch.no_grad():
                    objective,data_loss=loss()
                    correction=self.net.log_correction(phi)
                    prediction=self.net(phi,base).numpy()
                    row=dict(step=step,training=metric(y,prediction),fit_objective=float(objective),
                             physical_or_latent_data_loss=float(data_loss),objective_kind=self.objective_kind,
                             log_correction_rms=correction.square().mean(0).sqrt().tolist(),
                             mean_absolute_prediction_change=np.abs(prediction-baseline).mean(0).tolist(),
                             coefficient_l2=[float(c.square().sum()) for c in self.net.coefficients])
                if active_selection is not None:
                    sx,sy=active_selection[:2]
                    row['selection']=metric(sy,self.predict(sx))
                    row['train_selection_score_gap']=row['training']['score']-row['selection']['score']
                    if row['selection']['score']>best:
                        best=row['selection']['score']
                        chosen=step
                        state=copy.deepcopy(self.net.state_dict())
                curves.append(row)
        if state is not None:
            self.net.load_state_dict(state)
        self.steps=chosen
        return dict(steps=chosen,curves=curves,parameters=sum(p.numel() for p in self.net.parameters()),
                    mechanism=self.mechanism,objective_kind=self.objective_kind,
                    smoothing_epsilon_original_units=self.epsilon.tolist(),
                    selected_pairs=[[[m.fields[a],m.fields[b]] for a,b in m.pairs] for m in self.maps],
                    pair_graph_source='FIT_residual_labels_only',historical_field_supports=[m.fields for m in self.maps],
                    baseline_source='caller_supplied_lawful_T2_OOF_fit_and_fit_only_query_means',
                    baseline_audit_required_from_caller=True,query_targets_in_optimizer=False,
                    fixed_ignores_selection=fixed is not None)

    def predict(self,x):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=24 or not np.isfinite(x).all() or (x[:,-2:]<=0).any():
            raise ValueError('Invalid query features or baseline means')
        with torch.no_grad(),threadpool_limits(limits=1):
            p=self.net(self._phi(x),torch.tensor(x[:,-2:],dtype=torch.float64)).numpy()
        if not np.isfinite(p).all() or (p<=0).any():
            raise FloatingPointError('Invalid positive prediction')
        return p


def create(cfg):
    return Baseline(cfg) if cfg.get('mechanism',cfg.get('method'))=='baseline' else ResidualModel(cfg)


def recommended_configs():
    return [dict(id='L_actual_T2',method='baseline',mechanism='baseline',max_steps=0),
            dict(id='L_independent',method='independent',mechanism='independent',objective='original_l1',max_steps=80),
            dict(id='L_coupled',method='rate_time',mechanism='rate_time',objective='original_l1',max_steps=80)]


def mse_control_config():
    """Optional same-function objective diagnostic, not a seed sweep."""
    return dict(id='L_independent_mse',method='independent',mechanism='independent',objective='latent_mse',max_steps=80)
