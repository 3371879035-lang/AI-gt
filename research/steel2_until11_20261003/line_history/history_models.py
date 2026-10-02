"""Two direct, fit-local structural hypotheses. No jobs are launched here.

Worker API: fit_predict(config, Xfit, yfit, parent, Xquery, query_parent,
names, seed, selection_y=INNER_LABELS) OR selected_settings=FROZEN_SETTINGS.
Parent predictions are unused; no deployment model/weights are imported.
"""
import copy
import numpy as np
import torch
from torch import nn

PAIRS = [('coal_rate','all_quality'),('lower_press_diff','coke_rate'),
 ('upper_press_diff','coke_rate'),('fuel_rate','all_quality'),
 ('air_volume','oxygen'),('cold_air_press','hot_air_press'),
 ('upper_press_diff','lower_press_diff'),('total_press_diff','air_speed'),
 ('humidity','hot_air_temp'),('gas_rate','furnace_top_press'),
 ('consumption','pig'),('furnace_top_temp_avg','furnace_throat_temp')]


class FitTransform:
    def __init__(self, x, names):
        self.names=list(names)
        if len(names)!=22 or len(set(names))!=22 or 'spout_no' not in names:
            raise ValueError('22 unique official fields required')
        self.cat=names.index('spout_no'); self.num=[i for i in range(22) if i!=self.cat]
        x=np.asarray(x,float)
        self.center=np.nanmedian(np.where(np.isfinite(x),x,np.nan),axis=0)
        self.center=np.where(np.isfinite(self.center),self.center,0.)
        f=np.where(np.isfinite(x),x,self.center)
        self.scale=np.maximum(f.std(0),1e-5); self.levels=np.unique(f[:,self.cat])
        self.width=21+len(self.levels)+1
    def transform(self,x):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=22: raise ValueError('X[N,22] required')
        f=np.where(np.isfinite(x),x,self.center)
        z=np.clip((f[:,self.num]-self.center[self.num])/self.scale[self.num],-8,8)
        cat=np.column_stack([f[:,self.cat]==v for v in self.levels])
        unknown=~np.any(cat,axis=1)
        return np.c_[z,cat,unknown].astype('float32')


class OrthogonalFeatures:
    """Pair surfaces projected off all current-fit marginal functions.

    Projection is fit-only and re-used unchanged for query, so empirical fit
    orthogonality is not a claim of population/causal orthogonality.
    """
    def __init__(self,x,names,orthogonal=True):
        self.prep=FitTransform(x,names);z=self.prep.transform(x).astype(float)
        self.knots=np.quantile(z[:,:21],[.2,.4,.6,.8],axis=0).T
        self.mean=self.raw(z).mean(0);raw=self.raw(z)-self.mean
        self.scale=np.maximum(raw.std(0),.05)
        main=raw/self.scale
        self.groups=[list(range(j*5,(j+1)*5)) for j in range(21)]
        self.groups.append(list(range(105,main.shape[1])))
        fields=[names[i] for i in self.prep.num]
        self.pairs=[(fields.index(a),fields.index(b)) for a,b in PAIRS]
        products=self.products(main)
        augmented=np.c_[np.ones(len(main)),main]
        fitted_projection=np.linalg.lstsq(augmented,products,rcond=1e-7)[0]
        residual=products-augmented@fitted_projection
        # Raw and orthogonal arms share residual-derived scaling, so the arm
        # difference removes a marginal projection rather than changing units.
        self.projection=fitted_projection if orthogonal else np.zeros_like(fitted_projection)
        self.pair_scale=np.maximum(residual.std(0),.05)
        self.orthogonal=bool(orthogonal)
    def raw(self,z):
        numeric=z[:,:21]
        ramps=np.maximum(numeric[:,:,None]-self.knots[None],0)
        return np.c_[np.concatenate((numeric[:,:,None],ramps),axis=2).reshape(len(z),105),z[:,21:]]
    def products(self,main):
        return np.concatenate([(main[:,self.groups[a]][:,:,None]*main[:,self.groups[b]][:,None,:]).reshape(len(main),25) for a,b in self.pairs],axis=1)
    def transform(self,x):
        z=self.prep.transform(x).astype(float);main=(self.raw(z)-self.mean)/self.scale
        pair=(self.products(main)-np.c_[np.ones(len(main)),main]@self.projection)/self.pair_scale
        return main.astype('float32'),pair.astype('float32')


class SurfaceNet(nn.Module):
    def __init__(self,features,c):
        super().__init__();self.config=c;self.groups=features.groups;self.pairs=features.pairs
        self.main=nn.Parameter(torch.randn(features.scale.size,2)*.008)
        self.pair=nn.Parameter(torch.randn(len(self.pairs),25,2)*.002)
        self.bias=nn.Parameter(torch.zeros(2))
    def gates(self):
        norms=torch.stack([(self.main[g].square().sum(0)+1e-12).sqrt()-1e-6 for g in self.groups])
        if self.config['surface_arm']=='additive':return torch.zeros((len(self.pairs),2),device=norms.device)
        if self.config['surface_arm']=='orthogonal_open':return torch.ones((len(self.pairs),2),device=norms.device)
        s=norms/(norms+.08)
        return torch.stack([s[a]*s[b] for a,b in self.pairs])
    def forward(self,main,pair):
        coef=self.pair*self.gates()[:,None,:]
        return main@self.main+torch.einsum('bpk,pkt->bt',pair.reshape(len(pair),-1,25),coef)+self.bias
    def regularizer(self):
        # Adjacent hinge coefficients and tensor coefficients are smoothed;
        # this is a coefficient penalty, not an exact continuous Sobolev norm.
        main=sum(self.main[g][2:].diff(dim=0).square().mean() for g in self.groups[:21])
        p=self.pair.reshape(-1,5,5,2)
        return .0002*main+.001*(p.diff(dim=1).square().mean()+p.diff(dim=2).square().mean())+.0005*self.pair.square().mean()


class MetricLocalNet(nn.Module):
    """Learned kernel geometry; gradients pass through each affine ridge solve."""
    def __init__(self,din,c):
        super().__init__();self.config=c
        self.embedding=nn.Linear(din,8,bias=False)
        self.log_scale=nn.Parameter(torch.zeros(din));self.log_temperature=nn.Parameter(torch.tensor(0.))
        if c['metric_arm'].startswith('fixed'):
            for p in self.parameters():p.requires_grad_(False)
    def represent(self,x):
        # Keep nominal spout one-hot; never assign numeric category distance.
        direct=x*torch.exp(self.log_scale.clamp(-2,2))
        return direct,self.embedding(x)
    def forward(self,q,m,my,exclude=None):
        qd,qe=self.represent(q);md,me=self.represent(m)
        d=(qd[:,None,:]-md[None,:,:]).square().mean(2)+(qe[:,None,:]-me[None,:,:]).square().mean(2)
        logits=-d/(.35*torch.exp(self.log_temperature.clamp(-2,2)))
        if exclude is not None:
            if exclude.shape!=logits.shape:raise ValueError('Exclusion mask shape mismatch')
            if exclude.all(1).any():raise ValueError('No non-self memory')
            logits=logits.masked_fill(exclude,float('-inf'))
        w=torch.softmax(logits,1)
        if self.config['metric_arm'].endswith('constant'):
            return w@my, {'effective_neighbors':1/w.square().sum(1)}
        # Geometry and local coordinates share an embedding. Local intercept is
        # unpenalized except a numerical stabilizer; affine slopes are ridged.
        delta=me[None,:,:]-qe[:,None,:]
        design=torch.cat((torch.ones((*delta.shape[:2],1),dtype=delta.dtype),delta),2)
        gram=torch.einsum('bn,bni,bnj->bij',w,design,design)
        ridge=torch.eye(9,dtype=gram.dtype)*.08;ridge[0,0]=1e-5
        rhs=torch.einsum('bn,bni,nt->bit',w,design,my)
        beta=torch.linalg.solve(gram+ridge,rhs)
        return beta[:,0], {'effective_neighbors':1/w.square().sum(1),'slope_norm':beta[:,1:].square().sum((1,2)).sqrt()}


DEFAULTS=dict(line='surface',surface_arm='orthogonal_gate',metric_arm='learned_affine',
 max_epochs=160,patience=25,batch_size=64,lr=.003,weight_decay=.0003,memory_fraction=1.)


class HistoryModel:
    def __init__(self,net,c,features,center,scale,memory_x=None,memory_y=None):
        self.net=net;self.config=c;self.features=features;self.center=center;self.scale=scale
        self.memory_x=memory_x;self.memory_y=memory_y
    def latent(self,x,exclude=None):
        self.net.eval();out=[]
        if self.config['line']=='surface':
            a,b=self.features.transform(x)
            with torch.no_grad():
                for start in range(0,len(x),128):out.append(self.net(torch.from_numpy(a[start:start+128]),torch.from_numpy(b[start:start+128])).numpy())
        else:
            z=self.features.transform(x)
            with torch.no_grad():
                for start in range(0,len(x),64):
                    mask=None
                    if exclude is not None:mask=torch.arange(len(self.memory_x))[None,:]==torch.tensor(exclude[start:start+64])[:,None]
                    p,_=self.net(torch.from_numpy(z[start:start+64]),torch.from_numpy(self.memory_x),torch.from_numpy(self.memory_y),mask)
                    out.append(p.numpy())
        return np.concatenate(out) if out else np.empty((0,2),dtype='float32')
    def predict(self,x,parent=None):
        return np.exp(np.clip(self.center+self.scale*self.latent(x),-20,20))
    def predict_train(self,x,parent=None):
        ex=np.arange(len(x)) if self.config['line']=='metric_local' else None
        return np.exp(np.clip(self.center+self.scale*self.latent(x,ex),-20,20))
    def diagnostics(self,x,fit_rows=False):
        self.net.eval();q=np.asarray(x)[:64]
        with torch.no_grad():
            if self.config['line']=='surface':
                a,b=self.features.transform(q);g=self.net.gates()
                main=torch.from_numpy(a)@self.net.main
                pair=torch.einsum('bpk,pkt->bt',torch.from_numpy(b).reshape(len(q),-1,25),self.net.pair*g[:,None,:])
                norms=torch.stack([self.net.main[v].square().sum(0).sqrt() for v in self.net.groups])
                return dict(gates=g.tolist(),main_field_coefficient_norm=norms.tolist(),
                  main_target_std_normalized=main.std(0,unbiased=False).tolist(),
                  pair_target_std_normalized=pair.std(0,unbiased=False).tolist(),rows=min(64,len(x)))
            z=torch.from_numpy(self.features.transform(q));mask=None
            if fit_rows:mask=torch.arange(len(self.memory_x))[None,:]==torch.arange(len(q))[:,None]
            _,trace=self.net(z,torch.from_numpy(self.memory_x),torch.from_numpy(self.memory_y),mask)
            effective=trace['effective_neighbors'].numpy()
            return dict(effective_neighbors_quantiles=np.quantile(effective,[0,.25,.5,.75,1]).tolist(),
              slopes_L2_mean=float(trace['slope_norm'].mean()) if 'slope_norm' in trace else None,
              memory_rows=len(self.memory_x),sampled_fit_rows_with_self_exclusion=bool(fit_rows),rows=len(q))
    def save(self,path):
        if self.config['line']=='surface':
            features={**self.features.__dict__,'prep':self.features.prep.__dict__}
        else:features=self.features.__dict__
        # Only ordinary dictionaries/arrays/tensors cross the worker's isolated
        # importlib module boundary; pickle never needs to import this module.
        torch.save(dict(config=self.config,features=features,center=self.center,scale=self.scale,
            memory_x=self.memory_x,memory_y=self.memory_y,state=self.net.state_dict()),path)
    @classmethod
    def load(cls,path):
        torch.set_num_threads(1);v=torch.load(path,map_location='cpu',weights_only=False)
        c=v.pop('config');fstate=v.pop('features');s=v.pop('state')
        if c['line']=='surface':
            f=OrthogonalFeatures.__new__(OrthogonalFeatures);f.__dict__.update(fstate)
            prep=FitTransform.__new__(FitTransform);prep.__dict__.update(f.prep);f.prep=prep
        else:
            f=FitTransform.__new__(FitTransform);f.__dict__.update(fstate)
        net=SurfaceNet(f,c) if c['line']=='surface' else MetricLocalNet(f.width,c)
        net.load_state_dict(s);return cls(net,c,f,**v)


def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    torch.set_num_threads(1)
    if (selection_y is None)==(selected_settings is None):raise ValueError('Inner labels OR frozen refit settings required')
    if set(config)-set(DEFAULTS):raise ValueError('Unregistered configuration field')
    c={**DEFAULTS,**config}
    if selected_settings is not None:
        for k in DEFAULTS:
            if k in selected_settings and selected_settings[k]!=c[k]:raise ValueError('Refit mechanism differs')
    if c['line'] not in ('surface','metric_local'):raise ValueError('Unknown line')
    if c['surface_arm'] not in ('orthogonal_gate','orthogonal_open','raw_gate','additive'):raise ValueError('Unknown surface arm')
    if c['metric_arm'] not in ('learned_affine','learned_constant','fixed_affine','fixed_constant'):raise ValueError('Unknown metric arm')
    if not .25<=float(c['memory_fraction'])<=1 or not 1<=int(c['batch_size'])<=512:raise ValueError('Memory/batch bounds')
    epochs=int(c['max_epochs'] if selected_settings is None else selected_settings['epochs'])
    if not 1<=epochs<=350:raise ValueError('Positive frozen epoch required; no identity epoch0')
    x=np.asarray(x,float);y=np.asarray(y,float);query_x=np.asarray(query_x,float)
    if len(x)<8 or y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any():raise ValueError('Positive fit labels required')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all() or (selection_y<=0).any():raise ValueError('Inner label shape/domain')
    torch.manual_seed(int(seed));rng=np.random.default_rng(seed)
    center=np.median(np.log(y),0);scale=np.maximum(np.log(y).std(0),.001)
    f=OrthogonalFeatures(x,names,c['surface_arm']!='raw_gate') if c['line']=='surface' else FitTransform(x,names)
    net=SurfaceNet(f,c) if c['line']=='surface' else MetricLocalNet(f.width,c)
    tx=f.transform(x);ny=((np.log(y)-center)/scale).astype('float32')
    model=HistoryModel(net,c,f,center,scale,tx if c['line']=='metric_local' else None,ny if c['line']=='metric_local' else None)
    params=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=c['lr'],weight_decay=c['weight_decay']) if params else None
    if c['line']=='surface':tx=tuple(torch.from_numpy(v) for v in tx)
    else:tx=torch.from_numpy(tx)
    truth=torch.tensor(y,dtype=torch.float32);ym=torch.from_numpy(ny)
    lc=torch.tensor(center,dtype=torch.float32);ls=torch.tensor(scale,dtype=torch.float32)
    denom=torch.tensor(y.mean(0),dtype=torch.float32)
    curves=[];best=float('inf');best_epoch=1;state=None;stale=0
    for epoch in range(1,epochs+1):
        if callback:callback()
        net.train();order=rng.permutation(len(x));losses=[]
        for start in range(0,len(x),int(c['batch_size'])):
            if callback:callback()
            ix=order[start:start+int(c['batch_size'])]
            if opt is not None:opt.zero_grad()
            if c['line']=='surface':p=net(tx[0][ix],tx[1][ix]);reg=net.regularizer()
            else:
                count=min(len(x),max(4,int(len(x)*c['memory_fraction'])))
                mi=rng.choice(len(x),count,replace=False)
                exclude=torch.from_numpy(ix[:,None]==mi[None,:])
                p,_=net(tx[ix],tx[mi],ym[mi],exclude);reg=torch.tensor(0.)
            physical=(lc+ls*p).clamp(-20,20).exp()
            risk=((physical-truth[ix]).abs()/denom).mean();loss=risk+reg
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite objective')
            if opt is not None:
                loss.backward();nn.utils.clip_grad_norm_(params,5.);opt.step()
            losses.append(float(risk.detach()))
        row=dict(epoch=epoch,fit_physical_WMAPE_objective=float(np.mean(losses)))
        if epoch==1 or epoch%10==0 or epoch==epochs:row['fit_mechanism_diagnostics']=model.diagnostics(x,fit_rows=True)
        if selection_y is not None:
            pred=model.predict(query_x);value=float((np.abs(pred-selection_y).sum(0)/selection_y.sum(0)).mean())
            row['inner_selection_wmape']=value
            if value<best-1e-7:best=value;best_epoch=epoch;state=copy.deepcopy(net.state_dict());stale=0
            else:stale+=1
        curves.append(row)
        if opt is None or (selection_y is not None and stale>=c['patience']):break
    if state is not None:net.load_state_dict(state)
    curves[-1]['chosen_checkpoint_mechanism_diagnostics']=model.diagnostics(x,fit_rows=True)
    settings={**c,'epochs':best_epoch if selection_y is not None else epochs,'parent_used':False,
      'fit_only_preprocessing_and_memory':True,'target_order':['Iron','Time'],'direct_physical_L1':True,
      'no_epoch0_identity':True,'official_scores_used':False,'outer_labels_used':False}
    return dict(model=model,prediction=model.predict(query_x),train_prediction=model.predict_train(x),
      selected_settings=settings,curves=curves)
