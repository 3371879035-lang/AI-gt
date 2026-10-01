"""Convex physical LAD readout in an actual trained expert's tangent basis.

Prior random channel interactions and repeated energy optimization overfit the
small residual. Preserve the fit-local learned body and reduce its physical
head derivative features to a fixed eight-dimensional training-only subspace.
An exact LAD program learns corrections there. No new random encoder, query
normalization, or coefficient sweep; compare expert versus composition targets.
"""
from pathlib import Path
import joblib
import warnings
import numpy as np
from scipy import sparse
from scipy.optimize import linprog, OptimizeWarning
from threadpoolctl import threadpool_limits
from warm_channel_coupling import WarmChannelCoupling


def fit_tangent(design, residual, callback=lambda:None):
    callback();n,d=design.shape;matrix=sparse.csr_matrix(design);eye=sparse.eye(n,format='csr')
    lhs=sparse.vstack([sparse.hstack([matrix,-matrix,-eye]),sparse.hstack([-matrix,matrix,-eye])],format='csr')
    # Fixed movement-scaled penalty, no query- or official-derived strength.
    cost=np.r_[np.tile(.05*np.abs(design).mean(0),2),np.full(n,1/n)]
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',category=OptimizeWarning,message='Unrecognized options detected')
        result=linprog(cost,A_ub=lhs,b_ub=np.r_[residual,-residual],bounds=(0,None),method='highs',options={'threads':1})
    if not result.success:raise RuntimeError('Tangent LAD did not converge: '+result.message)
    callback();return result.x[:d]-result.x[d:2*d],float(result.fun)


def target_score_projection(design, residual, dimensions=8):
    """Train-only LAD gradient directions, independent of feature variance."""
    scale=np.maximum(np.abs(design).mean(0),1e-10)
    score=np.abs(design.T@np.sign(residual))/len(design)/scale
    selected=np.argsort(-score,kind='stable')[:min(dimensions,design.shape[1])]
    return np.eye(design.shape[1])[:,selected],selected,score[selected]


class WarmTangentLAD:
    def __init__(self,config,names,seed):
        self.config=dict(config);self.names=list(names);self.seed=int(seed);self.epochs=0

    def raw(self,x):
        state,log_value=self.body.original_state(x)
        state=state.numpy().astype(float).reshape(len(x),-1)
        original=np.exp(np.clip(log_value.numpy().astype(float),-25,25))
        return np.column_stack([np.ones(len(x)),state]),original

    def initialize(self,x,y,parent=None):
        # The unused random coupling module is never fitted or read out.
        self.body=WarmChannelCoupling({**self.config,'coupling':'bilinear','readout':'direct'},self.names,self.seed)
        self.body.initialize(x,y)
        raw,original=self.raw(x);self.scale=np.maximum(raw.std(0),1e-6);self.scale[0]=1
        standardized=raw/self.scale
        basis=self.config.get('basis_selection','variance')
        if basis=='target_score':
            if parent is None:raise ValueError('Fit-local parent required for supervised tangent basis')
            origin=parent[:,1] if self.config['tangent_target']=='composition' else original
            physical_design=standardized*original[:,None]
            self.projection,self.selected_features,self.training_feature_scores=target_score_projection(physical_design,y[:,1]-origin)
        elif basis=='variance':
            with threadpool_limits(limits=1):
                _,singular,right=np.linalg.svd(standardized,full_matrices=False)
            keep=min(8,int((singular>singular[0]*1e-8).sum()))
            if not keep:raise ValueError('No actual expert derivative features')
            self.projection=right[:keep].T
        else:raise ValueError('Unknown tangent representation selection')
        self.lower=float(y[:,1].min()*.25);self.upper=float(y[:,1].max()*4)
        return self.design(x)

    def design(self,x):
        raw,original=self.raw(x)
        # Physical derivative of exp(loghead): original Time × hidden features.
        return (raw/self.scale)@self.projection*original[:,None],original

    def predict(self,x,parent):
        out=np.asarray(parent,float).copy()
        if not self.epochs:return out
        design,_=self.design(x);delta=design@self.coefficients
        out[:,1]=np.clip(out[:,1]+self.config['member_coefficient']*delta,self.lower,self.upper)
        return out

    def save(self,path):
        path=Path(path);body_path=path.with_name(path.name+'.body')
        self.body.save(body_path)
        state={k:v for k,v in self.__dict__.items() if k!='body'}
        joblib.dump({'schema':'warm_tangent_lad_v1','state':state,'body_file':body_path.name},path)

    @classmethod
    def load(cls,path):
        path=Path(path);payload=joblib.load(path)
        if payload['schema']!='warm_tangent_lad_v1':raise ValueError('Wrong tangent checkpoint')
        if Path(payload['body_file']).name!=payload['body_file']:raise ValueError('Invalid tangent body path')
        obj=cls.__new__(cls);obj.__dict__.update(payload['state']);obj.body=WarmChannelCoupling.load(path.with_name(payload['body_file']))
        return obj


def fit_predict(config,x,y,parent,qx,qparent,names,seed,selection_y=None,selected_settings=None,callback=lambda:None):
    if selected_settings is not None and selection_y is not None:raise ValueError('Outer labels forbidden')
    if selected_settings is None and selection_y is None:raise ValueError('Internal selection required')
    target=config['tangent_target']
    if target not in ('expert','composition'):raise ValueError('Unknown tangent objective')
    basis=config.get('basis_selection','variance')
    fixed=dict(selected_settings) if selected_settings is not None else {'epochs':0,'tangent_target':target,'basis_selection':basis}
    if fixed['tangent_target']!=target:raise ValueError('Frozen target differs')
    if fixed.get('basis_selection','variance')!=basis:raise ValueError('Frozen representation differs')
    model=WarmTangentLAD(config,names,seed);curves=[]
    # Always initialize the legal body so the zero model is self-contained.
    design,original=model.initialize(x,y,parent)
    if selected_settings is None or fixed['epochs']:
        coefficient=config['member_coefficient'] if target=='composition' else 1.
        origin=parent[:,1] if target=='composition' else original
        model.coefficients,value=fit_tangent(coefficient*design,y[:,1]-origin,callback);model.epochs=1
        train=model.predict(x,parent)
        row={'iteration':1,'training_target':target,'retained_tangent_dimensions':design.shape[1],
             'basis_selection':basis,
             'solver_objective':value,'train_composition_time_mae':float(np.abs(train[:,1]-y[:,1]).mean()),
             'body_parameters_frozen':True,'fit_labels_only':True,'training_physical_target_mae':float(np.abs(origin+coefficient*design@model.coefficients-y[:,1]).mean())}
        if selection_y is not None:
            predicted=model.predict(qx,qparent);value=float(np.abs(predicted[:,1]-selection_y[:,1]).mean())
            row['internal_selection_time_mae']=value
            if value<float(np.abs(qparent[:,1]-selection_y[:,1]).mean()):fixed['epochs']=1
        curves.append(row);model.epochs=fixed['epochs']
    return {'model':model,'prediction':model.predict(qx,qparent),'train_prediction':model.predict(x,parent),
            'selected_settings':fixed,'selected_iterations':fixed['epochs'],'curves':curves}
