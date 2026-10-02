"""Hard non-oblivious axis-aligned trees, fit-local affine leaves, STE risk.

Architecture idea only: GRANDE/GradTree, arxiv2309.17130 and author GitHub.
Custom regression: bootstrap-CART fit-only initialization, local affine leaves,
uniform ensemble physical-L1, softsign backward surrogate, no instance weights
or external source/data/weights. STE is a biased surrogate, not a derivative
of the discontinuous hard forward function or a full paper reproduction.
"""
import copy
import numpy as np
import torch
from torch import nn
from sklearn.tree import DecisionTreeRegressor
from model_common import Preprocessor,threads
from projection_ridge_response import TIME_FIELDS

DEFAULTS=dict(target='time',routing='hard',origin='direct',field_schema='all',trees=16,depth=3,
    min_leaf=24,leaf_ridge=10.,slope_penalty=.001,leaf_lr=.003,route_lr=.005,
    batch_size=128,max_epochs=160,patience=25)

def softsign_probability(z):return .5+.5*z/(1+z.abs())
def hard_with_surrogate(hard,soft):return hard.detach()+(soft-soft.detach())

def path_probabilities(right,depth):
    # Breadth-first non-oblivious nodes: at each depth every branch has its
    # own feature choice/threshold, unlike one shared oblivious level split.
    if right.ndim!=3 or right.shape[2]!=2**depth-1:raise ValueError('Full binary node array required')
    mass=torch.ones((*right.shape[:2],1),dtype=right.dtype,device=right.device)
    for d in range(depth):
        p=right[:,:,2**d-1:2**(d+1)-1]
        mass=torch.stack([mass*(1-p),mass*p],dim=-1).flatten(2)
    return mass

def weighted_median(values,weights):
    if not np.sum(weights)>0:raise ValueError('Observed weighted fit rows required')
    ix=np.argsort(values,kind='stable');pos=np.searchsorted(np.cumsum(weights[ix]),weights.sum()/2,side='left')
    return float(values[ix[min(int(pos),len(ix)-1)]])

def initialization(z,target,c,rng):
    n,d=z.shape;t=c['trees'];nodes=2**c['depth']-1;leaves=2**c['depth']
    selectors=np.zeros((t,nodes,d),np.float32);thresholds=np.zeros((t,nodes),np.float32)
    centers=np.zeros((t,leaves,d),np.float32);bias=np.zeros((t,leaves),np.float32);coef=np.zeros((t,leaves,d),np.float32)
    field_scale=np.maximum(np.quantile(z,.75,axis=0)-np.quantile(z,.25,axis=0),.2).astype(np.float32)
    bootstrap=rng.poisson(1,size=(n,t)).astype(float)
    for k in range(t):
        w=bootstrap[:,k]
        if not w.sum():w[rng.integers(n)]=1
        tree=DecisionTreeRegressor(max_depth=c['depth'],min_samples_leaf=min(c['min_leaf'],max(2,n//4)),
            max_features=.75,random_state=int(rng.integers(2**31-1)))
        tree.fit(z,target,sample_weight=w);s=tree.tree_
        def walk(old,node,level,rows,fallback):
            rows=rows if len(rows) and w[rows].sum()>0 else fallback
            if level==c['depth']:
                leaf=node-nodes;ww=w[rows];zz=z[rows].astype(float);yy=target[rows]
                center=(zz*ww[:,None]).sum(0)/ww.sum();med=weighted_median(yy,ww);a=zz-center
                slope=np.linalg.solve(a.T@(a*ww[:,None])+np.eye(d)*c['leaf_ridge'],a.T@(ww*(yy-med)))
                centers[k,leaf]=center;bias[k,leaf]=med;coef[k,leaf]=slope
                return
            is_leaf=old<0 or s.children_left[old]==-1
            feature=int(rng.integers(d)) if is_leaf else int(s.feature[old])
            threshold=float(np.median(z[rows,feature])) if is_leaf else float(s.threshold[old])
            selectors[k,node,feature]=1.5;thresholds[k,node]=threshold
            mask=z[rows,feature]<=threshold
            walk(-1 if is_leaf else int(s.children_left[old]),2*node+1,level+1,rows[mask],rows)
            walk(-1 if is_leaf else int(s.children_right[old]),2*node+2,level+1,rows[~mask],rows)
        walk(0,0,0,np.arange(n),np.arange(n))
    return dict(selectors=selectors,thresholds=thresholds,centers=centers,bias=bias,coef=coef,
                field_scale=field_scale,bootstrap=bootstrap)

class HardTreeNet(nn.Module):
    def __init__(self,v,c):
        super().__init__();self.c=c
        for name in ['selectors','thresholds','bias','coef']:
            self.register_parameter(name,nn.Parameter(torch.as_tensor(v[name],dtype=torch.float32).detach().clone(),
                requires_grad=c['routing']!='frozen' if name in ['selectors','thresholds'] else True))
        for name in ['centers','field_scale']:
            self.register_buffer(name,torch.as_tensor(v[name],dtype=torch.float32).detach().clone())
        self.register_buffer('initial_selectors',self.selectors.detach().clone())
        self.register_buffer('initial_thresholds',self.thresholds.detach().clone())
    def routing_weights(self,x):
        soft=self.selectors.softmax(-1);hard=torch.zeros_like(soft).scatter_(-1,soft.argmax(-1,keepdim=True),1)
        chosen=hard_with_surrogate(hard,soft)
        values=torch.einsum('nd,tjd->ntj',x,chosen)
        scale=torch.einsum('d,tjd->tj',self.field_scale,chosen).clamp_min(.2)
        z=(values-self.thresholds[None])/scale[None]
        p=softsign_probability(z)
        if self.c['routing']!='soft':p=hard_with_surrogate((z>0).to(z.dtype),p)
        return path_probabilities(p,self.c['depth'])
    def forward(self,x):
        route=self.routing_weights(x)
        local=self.bias[None]+torch.einsum('ntld,tld->ntl',x[:,None,None,:]-self.centers[None],self.coef)
        return (route*local).sum(-1),route

class TreeModel:
    def __init__(self,net,c,prep,columns,center,scale,physical_scale,enabled=True,bootstrap_digest=None):
        self.net=net;self.config=c;self.prep=prep;self.columns=columns;self.center=center;self.scale=scale
        self.physical_scale=physical_scale;self.enabled=enabled;self.bootstrap_digest=bootstrap_digest
        self.target_index=1 if c['target']=='time' else 0
    def transformed(self,x):return self.prep.transform(x)[:,self.columns].copy()
    def physical(self,member,parent_value):
        v=self.center+self.scale*member.mean(1)
        if self.config['origin']=='residual':v=v+parent_value
        return v.clamp_min(1e-3)
    def predict(self,x,parent=None):
        threads();self.net.eval()
        if parent is None or np.asarray(parent).shape!=(len(x),2):raise ValueError('Matched parent required')
        out=np.asarray(parent,float).copy()
        if not self.enabled:
            if self.config['origin']!='residual':raise ValueError('Identity is residual-only')
            return out
        tx=self.transformed(x);values=[]
        with torch.no_grad():
            for k in range(0,len(tx),128):
                member,_=self.net(torch.from_numpy(tx[k:k+128]))
                pt=torch.tensor(parent[k:k+128,self.target_index],dtype=torch.float32)
                values.append(self.physical(member,pt).numpy())
        out[:,self.target_index]=np.concatenate(values) if values else np.empty(0);return out
    def diagnostics(self,x,y,parent):
        tx=torch.from_numpy(self.transformed(x[:128]))
        with torch.no_grad():
            _,route=self.net(tx);sel=self.net.selectors.argmax(-1)
            initial=self.net.initial_selectors.argmax(-1)
            return dict(fit_target_MAE=float(np.abs(self.predict(x,parent)[:,self.target_index]-y[:,self.target_index]).mean()),
                target=self.config['target'],
                mean_active_leaves_per_example=float((route>0).sum(-1).float().mean()),
                routing_mass_max_error=float((route.sum(-1)-1).abs().max()),
                changed_split_feature_count=int((sel!=initial).sum()),
                threshold_mean_motion=float((self.net.thresholds-self.net.initial_thresholds).abs().mean()),
                leaf_slope_L2=float(self.net.coef.norm()),actual_used_features=sorted(set(sel.flatten().tolist())),
                bootstrap_fit_digest=self.bootstrap_digest,enabled=self.enabled,
                hard_axis_aligned_forward=self.config['routing']!='soft',non_oblivious=True,
                backward_is_softsign_softmax_surrogate_not_true_hard_derivative=True,
                no_query_label_memory=True)
    def save(self,path):
        torch.save(dict(state=self.net.state_dict(),config=self.config,prep=self.prep.__dict__,columns=self.columns,
            center=self.center,scale=self.scale,physical_scale=self.physical_scale,enabled=self.enabled,bootstrap_digest=self.bootstrap_digest),path)
    @classmethod
    def load(cls,path):
        threads();v=torch.load(path,map_location='cpu',weights_only=False);s=v['state']
        prep=Preprocessor.__new__(Preprocessor);prep.__dict__.update(v['prep'])
        init={k:s[k] for k in ['selectors','thresholds','bias','coef','centers','field_scale']}
        net=HardTreeNet(init,v['config']);net.load_state_dict(s)
        return cls(net,v['config'],prep,v['columns'],v['center'],v['scale'],v['physical_scale'],v['enabled'],v['bootstrap_digest'])

def objective(model,tx,truth,parent_value):
    member,route=model.net(tx);risk=(model.physical(member,parent_value)-truth).abs().mean()/model.physical_scale
    penalty=model.config['slope_penalty']*model.net.coef.square().mean()
    return risk+penalty,dict(physical_target_L1=float(risk.detach()),affine_slope_cost=float(penalty.detach()),
        mean_active_leaves_per_example=float((route>0).sum(-1).float().mean().detach()))

def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    threads()
    if (selection_y is None)==(selected_settings is None):raise ValueError('Inner labels OR fixed refit required')
    if set(config)-set(DEFAULTS):raise ValueError('Unregistered config')
    c={**DEFAULTS,**config}
    if selected_settings is not None:c.update({k:selected_settings[k] for k in DEFAULTS if k in selected_settings})
    epochs=int(c['max_epochs'] if selected_settings is None else selected_settings['epochs'])
    if not 0<=epochs<=250 or c['routing'] not in ['hard','soft','frozen'] or c['origin'] not in ['direct','residual'] or c['field_schema'] not in ['all','time']:
        raise ValueError('Invalid finite mechanism/budget')
    if c['target'] not in ['time','iron'] or (c['target']=='iron' and c['field_schema']!='all'):raise ValueError('Invalid target schema')
    if not 2<=c['trees']<=32 or not 1<=c['depth']<=4 or not 2<=c['min_leaf']<=256 or not 1<=c['batch_size']<=512 or not 1<=c['patience']<=250:
        raise ValueError('Invalid tree budget')
    if not all(np.isfinite(c[k]) and c[k]>0 for k in ['leaf_ridge','leaf_lr','route_lr']) or not np.isfinite(c['slope_penalty']) or c['slope_penalty']<0:raise ValueError('Invalid finite fit risk')
    x,y,parent,query_x,query_parent=[np.asarray(a,float) for a in (x,y,parent,query_x,query_parent)]
    if len(x)<4 or x.shape!=(len(x),22) or y.shape!=(len(x),2) or parent.shape!=y.shape or query_x.shape!=(len(query_x),22) or query_parent.shape!=(len(query_x),2):raise ValueError('Wrong shape')
    if not all(np.isfinite(a).all() for a in (x,y,parent,query_x,query_parent)) or (y<=0).any():raise ValueError('Finite positive fit targets required')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=query_parent.shape or not np.isfinite(selection_y).all():raise ValueError('Bad inner labels')
    torch.manual_seed(seed);rng=np.random.default_rng(seed);prep=Preprocessor(x,names,0)
    numeric=[i for i,j in enumerate(prep.num_indices) if c['field_schema']=='all' or names[j] in TIME_FIELDS]
    columns=numeric+list(range(21,prep.output_dim));z=prep.transform(x)[:,columns].copy()
    residual=c['origin']=='residual';ti=1 if c['target']=='time' else 0
    target=y[:,ti]-parent[:,ti] if residual else y[:,ti]
    center=0. if residual else float(np.median(target));scale=max(float(target.std()),1e-3)
    v=initialization(z,(target-center)/scale,c,rng)
    import hashlib
    digest=hashlib.sha256(v['bootstrap'].tobytes()).hexdigest()
    net=HardTreeNet(v,c);model=TreeModel(net,c,prep,columns,center,scale,max(float(y[:,ti].std()),1e-3),True,digest)
    tx=torch.from_numpy(z);truth=torch.tensor(y[:,ti],dtype=torch.float32);pt=torch.tensor(parent[:,ti],dtype=torch.float32)
    groups=[dict(params=[net.bias,net.coef],lr=c['leaf_lr'])]
    if c['routing']!='frozen':groups.append(dict(params=[net.selectors,net.thresholds],lr=c['route_lr']))
    opt=torch.optim.Adam(groups)
    initial=model.diagnostics(x,y,parent);curves=[dict(epoch=0,fit_target_MAE=initial['fit_target_MAE'],target=c['target'],tree_diagnostics=initial,
        initialization_fits_current_fit_labels=True,epoch0_is_not_untrained_parent_identity=True)]
    best=float('inf');state=None;best_epoch=0;best_enabled=True;stale=0
    if selection_y is not None:
        best=float(np.abs(model.predict(query_x,query_parent)[:,ti]-selection_y[:,ti]).mean())
        curves[0]['selection_target_MAE']=best;state=copy.deepcopy(net.state_dict())
        if residual:
            identity=float(np.abs(query_parent[:,ti]-selection_y[:,ti]).mean());curves[0]['parent_identity_selection_target_MAE']=identity
            if identity<=best:best=identity;best_enabled=False
    for epoch in range(1,epochs+1):
        if callback:callback()
        net.train();order=rng.permutation(len(x));stats=[]
        for start in range(0,len(x),c['batch_size']):
            ix=order[start:start+c['batch_size']];opt.zero_grad();loss,stat=objective(model,tx[ix],truth[ix],pt[ix])
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite tree risk')
            loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step();stats.append(stat)
            with torch.no_grad():net.selectors.clamp_(-8,8);net.thresholds.clamp_(-8,8)
        row=dict(epoch=epoch,**{k:float(np.mean([s[k] for s in stats])) for k in stats[0]})
        if epoch==1 or epoch%10==0 or epoch==epochs:row['tree_diagnostics']=model.diagnostics(x,y,parent)
        if selection_y is not None:
            value=float(np.abs(model.predict(query_x,query_parent)[:,ti]-selection_y[:,ti]).mean());row['selection_target_MAE']=value
            if value<best-1e-7:best=value;best_epoch=epoch;best_enabled=True;state=copy.deepcopy(net.state_dict());stale=0
            else:stale+=1
        curves.append(row)
        if selection_y is not None and stale>=c['patience']:break
    if state is not None:net.load_state_dict(state)
    model.enabled=best_enabled if selection_y is not None else bool(selected_settings.get('enabled',True))
    if not model.enabled and not residual:raise ValueError('Identity is residual-only')
    curves[-1]['chosen_checkpoint_tree_diagnostics']=model.diagnostics(x,y,parent)
    settings={**c,'epochs':best_epoch if selection_y is not None else epochs,'enabled':model.enabled,
        'chosen_origin':'parent_identity' if not model.enabled else 'fit_initialized_tree_plus_selected_gradient_epochs',
        'current_fit_only':True,'other_target_parent_bitwise_unchanged':True,'target_parent_used_only_for_residual_origin':residual,
        'fit_Cart_initializer_is_label_supervised_not_external_pretraining':True,
        'STE_is_biased_backward_surrogate':True,'not_full_GRANDE_or_Dream_RSI_RRSI':True}
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),selected_settings=settings,curves=curves)
