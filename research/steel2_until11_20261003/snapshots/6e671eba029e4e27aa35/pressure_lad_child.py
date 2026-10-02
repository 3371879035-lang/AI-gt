"""A1 child: independent physical-LAD curves with pressure coordinates.

Three exact controls share the robust convex solver, targetwise checkpoint
selection and regularization. No warm model, parent residual or query labels.
"""
import copy
import numpy as np
import torch
from threadpoolctl import threadpool_limits

IRON=['air_volume','oxygen','pig','total_press_diff','consumption','fuel_rate',
 'furnace_throat_temp','hot_air_temp','all_quality','lower_press_diff',
 'coal_rate','air_press_ratio']
TIME=['total_press_diff','upper_press_diff','lower_press_diff','furnace_throat_temp',
 'hot_air_temp','coal_rate','all_quality','air_press_ratio','coke_rate']
PAIRS=[('coal_rate','all_quality'),('lower_press_diff','coke_rate'),
 ('upper_press_diff','coke_rate'),('fuel_rate','all_quality'),
 ('air_volume','oxygen'),('cold_air_press','hot_air_press'),
 ('upper_press_diff','lower_press_diff'),('total_press_diff','air_speed'),
 ('humidity','hot_air_temp'),('gas_rate','furnace_top_press'),
 ('consumption','pig'),('furnace_top_temp_avg','furnace_throat_temp')]
DEFAULTS=dict(arm='pressure_child',max_epochs=35,smooth_absolute=.05,
             regularization=.0005)


class Features:
    def __init__(self,x,names,target,arm):
        if len(names)!=22 or len(set(names))!=22 or 'spout_no' not in names:raise ValueError('Official 22 names')
        self.names=list(names);self.target=int(target);self.arm=arm
        x=np.asarray(x,float);self.raw_fill=np.nanmedian(np.where(np.isfinite(x),x,np.nan),0)
        self.raw_fill=np.where(np.isfinite(self.raw_fill),self.raw_fill,0.)
        fields=[n for n in names if n!='spout_no'] if arm=='solver_control' else list(IRON if target==0 else TIME)
        if arm=='pressure_child':
            replace={'total_press_diff':'pressure_total','upper_press_diff':'pressure_balance','lower_press_diff':'pressure_closure'}
            # Iron uses total+balance; Time uses total+balance+closure. Actual
            # pressure closure is near zero in this fit; its scale is floored.
            if target==0:replace['lower_press_diff']='pressure_balance'
            fields=[replace.get(n,n) for n in fields]
        self.fields=fields
        filled=np.where(np.isfinite(x),x,self.raw_fill);self.levels=np.unique(filled[:,names.index('spout_no')])
        numeric=self.numeric(x);self.center=np.median(numeric,0);self.scale=np.maximum(numeric.std(0),1e-5)
        z=np.clip((numeric-self.center)/self.scale,-8,8)
        self.knots=np.quantile(z,[.2,.4,.6,.8],axis=0).T
        main=self.main_raw(x);self.main_center=main.mean(0);self.main_scale=np.maximum(main.std(0),.05)
        main=(main-self.main_center)/self.main_scale
        self.pair_names=[p for p in PAIRS if p[0] in fields and p[1] in fields]
        if arm=='pressure_child':
            self.pair_names=([('coal_rate','all_quality'),('fuel_rate','all_quality'),('air_volume','oxygen'),('consumption','pig')]
              if target==0 else [('coal_rate','all_quality'),('pressure_total','coke_rate'),('pressure_balance','coke_rate'),('pressure_total','pressure_balance')])
        self.pairs=[(fields.index(a),fields.index(b)) for a,b in self.pair_names]
        raw_pair=self.products(main);a=np.c_[np.ones(len(x)),main]
        self.projection=np.linalg.lstsq(a,raw_pair,rcond=1e-7)[0]
        residual=raw_pair-a@self.projection;self.pair_scale=np.maximum(residual.std(0),.05)
        self.main_width=main.shape[1]
        self.width=1+self.main_width+raw_pair.shape[1]
        self.penalty=np.eye(self.width);self.penalty[0,0]=1e-8
        # Same hinge smoothness and complete tensor-axis smoothness in all arms.
        for j in range(len(fields)):
            sl=slice(1+5*j,1+5*(j+1));diff=np.diff(np.eye(5),axis=0)
            self.penalty[sl,sl]+=diff.T@diff
        diff=np.diff(np.eye(5),axis=0);rough=diff.T@diff
        for j in range(len(self.pairs)):
            sl=slice(1+self.main_width+j*25,1+self.main_width+(j+1)*25)
            self.penalty[sl,sl]+=np.kron(rough,np.eye(5))+np.kron(np.eye(5),rough)
    def numeric(self,x):
        f=np.where(np.isfinite(np.asarray(x,float)),x,self.raw_fill)
        get=lambda n:f[:,self.names.index(n)]
        upper=get('upper_press_diff');lower=get('lower_press_diff');total=get('total_press_diff')
        values={'pressure_total':total,
          'pressure_balance':(upper-lower)/np.maximum(abs(upper)+abs(lower),1e-5),
          'pressure_closure':(total-upper-lower)/np.maximum(abs(total),1e-5)}
        return np.column_stack([values[n] if n in values else get(n) for n in self.fields])
    def main_raw(self,x):
        z=np.clip((self.numeric(x)-self.center)/self.scale,-8,8)
        ramps=np.maximum(z[:,:,None]-self.knots[None],0.)
        basis=np.concatenate((z[:,:,None],ramps),2).reshape(len(x),-1)
        filled=np.where(np.isfinite(np.asarray(x,float)),x,self.raw_fill);cat=filled[:,self.names.index('spout_no')]
        onehot=np.column_stack([cat==v for v in self.levels[:-1]]) if len(self.levels)>1 else np.empty((len(x),0))
        unknown=~np.isin(cat,self.levels)
        return np.c_[basis,onehot,unknown]
    def products(self,main):
        if not self.pairs:return np.empty((len(main),0))
        return np.concatenate([(main[:,a*5:(a+1)*5,None]*main[:,None,b*5:(b+1)*5]).reshape(len(main),25) for a,b in self.pairs],1)
    def transform(self,x):
        main=(self.main_raw(x)-self.main_center)/self.main_scale;a=np.c_[np.ones(len(x)),main]
        pair=(self.products(main)-a@self.projection)/self.pair_scale
        return np.c_[a,pair]


def objective(a,truth,beta,penalty,weight,config):
    residual=a@beta-truth
    return float(weight*np.sqrt(residual**2+config['smooth_absolute']**2).mean()+
                 .5*config['regularization']*beta@penalty@beta)


def irls_update(a,truth,beta,penalty,weight,config):
    residual=a@beta-truth;w=1/np.sqrt(residual**2+config['smooth_absolute']**2)
    gram=weight*(a.T*w)@a/len(a)+config['regularization']*penalty
    rhs=weight*(a.T@(w*truth))/len(a)
    proposal=np.linalg.solve(gram,rhs)
    before=objective(a,truth,beta,penalty,weight,config);fraction=1.
    for _ in range(16):
        next_beta=beta+fraction*(proposal-beta);after=objective(a,truth,next_beta,penalty,weight,config)
        if after<=before+1e-10:return next_beta,dict(before=before,after=after,step=fraction,accepted=True)
        fraction*=.5
    return beta.copy(),dict(before=before,after=before,step=0.,accepted=False)


class PressureLADModel:
    def __init__(self,config,features,beta,center,scale,lower):
        self.config=config;self.features=features;self.beta=beta;self.center=center;self.scale=scale;self.lower=lower
    def raw_predict(self,x):
        return np.column_stack([self.center[t]+self.scale[t]*(self.features[t].transform(x)@self.beta[t]) for t in range(2)])
    def predict(self,x,parent=None):
        with threadpool_limits(limits=1):return np.maximum(self.raw_predict(x),self.lower)
    def diagnostics(self,x):
        return dict(positive_floor_count=(self.raw_predict(x)<self.lower).sum(0).tolist(),
          raw_prediction_min=self.raw_predict(x).min(0).tolist(),
          numerical_fields=[f.fields for f in self.features],pair_names=[f.pair_names for f in self.features],
          design_width=[f.width for f in self.features],coef_norm=[float(np.linalg.norm(b)) for b in self.beta])
    def save(self,path):torch.save({**self.__dict__,'features':[f.__dict__ for f in self.features]},path)
    @classmethod
    def load(cls,path):
        v=torch.load(path,map_location='cpu',weights_only=False);features=[]
        for d in v.pop('features'):
            f=Features.__new__(Features);f.__dict__.update(d);features.append(f)
        return cls(features=features,**v)


def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,
                selection_y=None,selected_settings=None,callback=None):
    torch.set_num_threads(1)
    if (selection_y is None)==(selected_settings is None):raise ValueError('Inner labels XOR frozen refit')
    if set(config)-set(DEFAULTS):raise ValueError('Unknown config')
    c={**DEFAULTS,**config}
    if c['arm'] not in ('solver_control','schema_control','pressure_child'):raise ValueError('Unknown structural arm')
    if selected_settings is not None:
        if any(selected_settings[k]!=c[k] for k in DEFAULTS):raise ValueError('Frozen mechanism differs')
        epochs=[int(v) for v in selected_settings['target_epochs']]
    else:epochs=[int(c['max_epochs'])]*2
    if len(epochs)!=2 or any(not 1<=v<=80 for v in epochs):raise ValueError('Positive IRLS budget')
    x=np.asarray(x,float);y=np.asarray(y,float);query_x=np.asarray(query_x,float)
    if y.shape!=(len(x),2) or len(x)<8 or not np.isfinite(y).all() or (y<=0).any():raise ValueError('Positive official fit labels')
    if selection_y is not None:
        selection_y=np.asarray(selection_y,float)
        if selection_y.shape!=(len(query_x),2) or not np.isfinite(selection_y).all() or (selection_y<=0).any():raise ValueError('Inner labels')
    center=np.median(y,0);scale=np.maximum(y.std(0),1e-4);lower=np.maximum(y.min(0)*.1,1e-4)
    curves=[];features=[];betas=[];chosen=[]
    with threadpool_limits(limits=1):
        for target in range(2):
            if callback:callback()
            f=Features(x,names,target,c['arm']);a=f.transform(x);qy=f.transform(query_x)
            truth=(y[:,target]-center[target])/scale[target]
            weight=float(scale[target]/y[:,target].mean())
            beta=np.zeros(f.width);beta[0]=float(np.median(truth))
            best=float('inf');best_beta=None;best_epoch=1
            for epoch in range(1,epochs[target]+1):
                if callback:callback()
                beta,step=irls_update(a,truth,beta,f.penalty,weight,c)
                raw=center[target]+scale[target]*(a@beta)
                row=dict(target=target,epoch=epoch,fit_WMAPE=float(abs(raw-y[:,target]).sum()/y[:,target].sum()),
                  smooth_convex_objective=step['after'],step=step['step'],accepted=step['accepted'],
                  objective_increased=step['after']>step['before']+1e-10,
                  fit_positive_floor_count=int((raw<lower[target]).sum()))
                if selection_y is not None:
                    p=np.maximum(center[target]+scale[target]*(qy@beta),lower[target])
                    value=float(abs(p-selection_y[:,target]).sum()/selection_y[:,target].sum())
                    row['inner_target_WMAPE']=value
                    if value<best-1e-9:best=value;best_beta=beta.copy();best_epoch=epoch
                curves.append(row)
            if best_beta is not None:beta=best_beta
            features.append(f);betas.append(beta);chosen.append(best_epoch if selection_y is not None else epochs[target])
        model=PressureLADModel(c,features,betas,center,scale,lower)
        curves[-1]['chosen_checkpoint_diagnostics']=model.diagnostics(x)
        settings={**c,'epochs':max(chosen),'target_epochs':chosen,'target_order':['Iron','Time'],
          'parent_used':False,'independent_target_selection':True,'convex_smooth_physical_LAD_fit':True,
          'positive_floor_is_fixed_fit_minimum_not_query_calibration':True,'official_scores_used':False,
          'query_labels_only_inner_selection':True,'seed_unused_deterministic_solver':True}
        return dict(model=model,prediction=model.predict(query_x),train_prediction=model.predict(x),
                    selected_settings=settings,curves=curves)
