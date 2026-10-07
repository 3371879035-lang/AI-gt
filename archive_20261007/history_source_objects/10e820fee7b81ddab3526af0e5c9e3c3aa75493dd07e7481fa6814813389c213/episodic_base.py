"""Fit-only cross-spout episodic first-order adaptation; matched unadapted-gradient control."""

import os, ctypes, copy, pathlib, json, hashlib



def free():



    class S(ctypes.Structure):

        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ('total', 'avail', 'page', 'availpage', 'virt', 'availvirt', 'extended')]

    s = S()

    s.length = ctypes.sizeof(s)

    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))

    return s.avail / 2 ** 30

if free() < 5.9:

    raise MemoryError('Preimport5.9GiB; no waiting')

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):

    os.environ[key] = '1'

import numpy as np, torch

from torch import nn

from threadpoolctl import threadpool_limits

torch.set_num_threads(1)

try:
    torch.set_num_interop_threads(1)
except RuntimeError as error:
    if torch.get_num_interop_threads()!=1:
        raise RuntimeError("Interop setting failed and observed count is not1") from error
if torch.get_num_threads()!=1 or torch.get_num_interop_threads()!=1:
    raise RuntimeError("Native Torch thread counts not verified1")

NATIVE = threadpool_limits(limits=1)

FIXED = dict(width=64,max_epochs=128,selection_patience=32,learning_rate=.001,inner_step=.001,update_scope='one_full_fit_episode',objective='first_order_cross_spout_physical_Time_L1',head_origin='zero_delta_s_zero_offset')

SEED=2026100301



def guard(callback=None):

    if free() < 5:

        raise MemoryError('Runtime reserve5GiB')

    if callback:

        callback()



class Prep:



    def __init__(self, x, names):

        self.names = list(names)

        self.cat = self.names.index('spout_no')

        self.num = [i for i in range(len(names)) if i != self.cat]

        self.center = np.nanmedian(np.where(np.isfinite(x), x, np.nan), axis=0)

        self.center = np.where(np.isfinite(self.center), self.center, 0.0)

        f = np.where(np.isfinite(x), x, self.center)

        self.scale = np.maximum(f[:, self.num].std(0), 1e-06)

        self.levels = sorted(set(f[:, self.cat].tolist()))



    def transform(self, x):

        x = np.asarray(x, float)

        if x.ndim != 2 or x.shape[1] != len(self.names):

            raise ValueError('Input schema')

        f = np.where(np.isfinite(x), x, self.center)

        cat = np.column_stack([f[:, self.cat] == v for v in self.levels])

        return np.c_[np.tanh((f[:, self.num] - self.center[self.num]) / (2 * self.scale)), cat, ~cat.any(1)].astype(np.float64)



    def state(self):

        return dict(names=self.names, cat=self.cat, num=self.num, center=self.center.tolist(), scale=self.scale.tolist(), levels=self.levels)



    @classmethod

    def restore(cls, s):

        p = cls.__new__(cls)

        p.__dict__.update(s)

        p.center = np.asarray(p.center)

        p.scale = np.asarray(p.scale)

        return p



class Net(nn.Module):



    def __init__(self, d):

        super().__init__()

        self.body = nn.Sequential(nn.Linear(d, 64, dtype=torch.float64), nn.SiLU(), nn.Linear(64, 64, dtype=torch.float64), nn.SiLU())

        self.head = nn.Linear(64, 2, dtype=torch.float64)

        nn.init.zeros_(self.head.weight)

        nn.init.zeros_(self.head.bias)



    def forward(self, z):

        return self.head(self.body(z))



    def features(self, z):

        return self.body(z)



class Model:



    def __init__(self, c, prep, center, scale, net=None):

        self.c = c

        self.prep = prep

        self.center = center

        self.scale = scale

        self.net = net



    def values(self, x, parent):

        with torch.no_grad():

            v = self.net(torch.from_numpy(self.prep.transform(x))).numpy()

            return (parent[:, 1] + v[:, 0] * (parent[:, 1] - self.center) + self.scale * v[:, 1], 1 + v[:, 0])



    def predict(self, x, parent):

        guard()

        p = np.asarray(parent, float).copy()

        if p.shape != (len(x), 2) or not np.isfinite(p).all() or (p <= 0).any():

            raise ValueError('Positive matched parent')

        if self.net is not None:

            raw, _ = self.values(x, p)

            if not np.isfinite(raw).all():

                raise FloatingPointError('Finite Time')

            p[:, 1] = np.maximum(raw, 1e-06)

        return p



    def save(self, path):

        torch.save(dict(schema='episodic_transfer_v1', c=self.c, prep=self.prep.state(), center=self.center, scale=self.scale, weights=None if self.net is None else self.net.state_dict()), path)



    @classmethod

    def load(cls, path):

        guard()

        s = torch.load(path, map_location='cpu', weights_only=True)

        if s['schema'] != 'episodic_transfer_v1' or any((s['c'][k] != v for k, v in FIXED.items())):

            raise ValueError('Frozen source schema')

        prep = Prep.restore(s['prep'])

        net = None

        if s['weights'] is not None:

            net = Net(len(prep.num) + len(prep.levels) + 1)

            net.load_state_dict(s['weights'])

            net.eval()

        return cls(s['c'], prep, s['center'], s['scale'], net)



def episode_masks(groups,epoch):

    levels=sorted(set(groups))

    if len(levels)<2:raise ValueError('Two supported fit spouts required')

    held=levels[(epoch-1)%len(levels)]

    return [v!=held for v in groups],[v==held for v in groups],held



def clock(settings,c):

    if settings is None:return 128

    if type(settings.get('epochs')) is not int or not 0<=settings['epochs']<=128:raise ValueError('Genuine integer ownrefit clock')

    if set(settings)!=set(c)|{'epochs'} or any(settings[k]!=v for k,v in c.items()):raise ValueError('Ownrefit recipe drift')

    return settings['epochs']



def episode_gradients(net,z,p,truth,groups,center,scale,epoch,arm):

    from torch.func import functional_call

    names,parameters=zip(*net.named_parameters())

    a,b,held=episode_masks(groups.tolist(),epoch)

    a=torch.tensor(a,dtype=torch.bool);b=torch.tensor(b,dtype=torch.bool)

    def risk(output,ix):

        raw=p[ix]+output[:,0]*(p[ix]-center)+scale*output[:,1]

        return (raw.clamp_min(1e-6)-truth[ix]).abs().mean()/center

    # Uniform domain risk on the support, rather than changing domain sizes.

    train=torch.stack([risk(net(z[groups==level]),groups==level) for level in torch.unique(groups[a])]).mean()

    ga=torch.autograd.grad(train,parameters)

    proposed={name:(v.detach()-.001*g.detach()).requires_grad_(True) for name,v,g in zip(names,parameters,ga)}

    # Both arms construct identical candidate update; sole intervention is held

    # risk evaluation at candidate parameters vs unchanged parameters.

    fast=proposed if arm=='adapted' else {name:v.detach().clone().requires_grad_(True) for name,v in zip(names,parameters)}

    test=risk(functional_call(net,fast,(z[b],),strict=True),b)

    gb=torch.autograd.grad(test,tuple(fast.values()))

    gradients=[.5*(g.detach()+h.detach()) for g,h in zip(ga,gb)]

    diag=dict(held_fit_spout=float(held),support_rows=int(a.sum()),held_rows=int(b.sum()),support_risk=float(train.detach()),held_risk_at_evaluated_parameters=float(test.detach()),candidate_update_norm=float(sum((.001*g.detach()).square().sum() for g in ga).sqrt()),gradient_pair_dot=float(sum((g.detach()*h.detach()).sum() for g,h in zip(ga,gb))),training_VJP_calls=2,second_order_derivatives=False)

    return gradients,diag



def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):

    guard(callback)

    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection XOR ownrefit')

    if set(config)-{'arm'} or config.get('arm') not in ('adapted','unadapted'):raise ValueError('Fixed two arms')

    if type(seed) is not int or seed!=SEED:raise ValueError('Fixed seed')

    c={**FIXED,'arm':config['arm']};budget=clock(selected_settings,c)

    x,y,parent,query_x,query_parent=[np.asarray(v,float) for v in (x,y,parent,query_x,query_parent)]

    if len(names)!=22 or len(set(names))!=22 or x.shape!=(len(x),22) or query_x.shape!=(len(query_x),22):raise ValueError('Named22 schema')

    if y.shape!=(len(x),2) or parent.shape!=y.shape or query_parent.shape!=(len(query_x),2):raise ValueError('Target/parent shape')

    if any(not np.isfinite(v).all() or (v<=0).any() for v in (y,parent,query_parent)):raise ValueError('Positive fit labels and legalparents')

    if selection_y is not None:

        sy=np.asarray(selection_y,float)

        if sy.shape!=query_parent.shape or not np.isfinite(sy).all() or (sy<=0).any():raise ValueError('Inner metric only')

    prep=Prep(x,names);groups=x[:,prep.cat]

    if not np.isfinite(groups).all():raise ValueError('Finite fit spout domains')

    levels,counts=np.unique(groups,return_counts=True)

    if len(levels)<2 or counts.min()<16:raise ValueError('Fit spouts each>=16')

    center=float(np.median(y[:,1]));scale=max(float(np.median(abs(y[:,1]-center))),1e-6)

    z=torch.from_numpy(prep.transform(x));tg=torch.from_numpy(groups);p=torch.from_numpy(parent[:,1]);truth=torch.from_numpy(y[:,1])

    model=Model(c,prep,center,scale);terminal=model;chosen=0;stale=0;updates=0;curves=[dict(epoch=0,fit_time_mae_min=float(abs(parent[:,1]-y[:,1]).mean()))]

    if selection_y is not None:best=float(abs(query_parent[:,1]-sy[:,1]).mean());curves[0]['selection_time_mae_min']=best

    if budget:

        torch.manual_seed(seed);net=Net(z.shape[1]);work=Model(c,prep,center,scale,net);opt=torch.optim.Adam(net.parameters(),lr=.001)

        if not np.array_equal(work.predict(x,parent),parent):raise ValueError('Exact originalparent origin')

        for epoch in range(1,budget+1):

            guard(callback);opt.zero_grad(set_to_none=True);gradients,diag=episode_gradients(net,z,p,truth,tg,center,scale,epoch,c['arm'])

            for parameter,g in zip(net.parameters(),gradients):parameter.grad=g

            norm=float(nn.utils.clip_grad_norm_(net.parameters(),5.))

            if not np.isfinite(norm):raise FloatingPointError('Finite firstorder meta-gradient')

            opt.step();updates+=1;row=dict(epoch=epoch,fit_time_mae_min=float(abs(work.predict(x,parent)[:,1]-y[:,1]).mean()),gradient_norm=norm,**diag)

            if selection_y is not None:

                metric=float(abs(work.predict(query_x,query_parent)[:,1]-sy[:,1]).mean());row['selection_time_mae_min']=metric

                if metric<best-1e-10:best=metric;chosen=epoch;model=copy.deepcopy(work);stale=0

                else:stale+=1

            else:model=work;chosen=epoch

            curves.append(row)

            if selection_y is not None and stale>=32:break

        terminal=copy.deepcopy(work)

    diagnostics=dict(fit_rows=len(x),optimizer_updates=updates,training_VJP_calls=2*updates,actual_passes=updates,fit_domain_levels=levels.tolist(),fit_domain_counts=counts.tolist(),prep_fingerprint=hashlib.sha256(json.dumps(prep.state(),sort_keys=True).encode()).hexdigest(),fit_center=center,fit_scale=scale,Iron_serving_unchanged=True,query_labels_in_fit=False,query_features_in_fit=False,second_order_derivatives=False,not_exact_gradient_of_bilevel_objective=True,global_fit_prep_and_label_scale_shared_by_episode=True,episode_parent_teacher_not_domain_excluded=True,selection_labels_checkpoint_stop_only=selection_y is not None,cap_exhausted=updates==128,stationarity_or_convergence_proved=False,author_reproduction=False)

    return dict(model=model,terminal_model=terminal,learned_model=terminal if budget else None,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),curves=curves,diagnostics=diagnostics,selected_settings={**c,'epochs':chosen})

