"""Fit-only cross-fitted observed-Iron privileged teacher versus zero privilege.
Student serving has only raw official fields; no Iron label or teacher serving.
"""
import copy,ctypes,hashlib,pickle
def free():
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','avail','page','availpage','virt','availvirt','extended')]
    s=S();s.length=ctypes.sizeof(s);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s));return s.avail/2**30
if free()<5.9:raise MemoryError('Preimport RAM5.9')
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
NATIVE=threadpool_limits(limits=1)
DEFAULTS=dict(arm='observed_iron',teacher_folds=3,teacher_iterations=80,max_epochs=80,max_depth=3,min_samples_leaf=16,learning_rate=.05)
def guard(callback=None):
    if free()<5:raise MemoryError('Reserve5GiB')
    if callback:callback()
def ih(rows):return hashlib.sha256(np.asarray(rows,dtype='<i8').tobytes()).hexdigest()
class Prep:
    def __init__(self,x,names):
        self.names=list(names);self.cat=names.index('spout_no');self.numeric=[i for i in range(len(names)) if i!=self.cat]
        self.center=np.nanmedian(np.where(np.isfinite(x),x,np.nan),axis=0);self.center=np.where(np.isfinite(self.center),self.center,0.)
        f=np.where(np.isfinite(x),x,self.center);self.scale=np.maximum(f[:,self.numeric].std(0),1e-6);self.levels=sorted(set(f[:,self.cat].tolist()))
    def transform(self,x):
        f=np.where(np.isfinite(x),x,self.center);cat=np.column_stack([f[:,self.cat]==v for v in self.levels]);return np.c_[(f[:,self.numeric]-self.center[self.numeric])/self.scale,cat,~cat.any(1)]
def learner(c,iterations,seed):
    return GradientBoostingRegressor(loss='absolute_error',n_estimators=int(iterations),learning_rate=c['learning_rate'],max_depth=c['max_depth'],min_samples_leaf=c['min_samples_leaf'],subsample=1.,random_state=int(seed))
def soft_targets(c,x,y,names,seed,callback=None):
    prediction=np.full(len(x),np.nan);trace=[]
    for fold,(train,held) in enumerate(KFold(n_splits=3,shuffle=True,random_state=int(seed)).split(x)):
        guard(callback)
        if np.intersect1d(train,held).size:raise ValueError('Teacher holdout overlaps Time supervision')
        prep=Prep(x[train],names);center=float(y[train,0].mean());scale=max(float(y[train,0].std()),1e-6)
        a=(y[train,0]-center)/scale if c['arm']=='observed_iron' else np.zeros(len(train))
        b=(y[held,0]-center)/scale if c['arm']=='observed_iron' else np.zeros(len(held))
        # held rows are INSIDE current official fit; their Iron is privileged,
        # their Time is NOT a teacher training/selection/early-stop input.
        train_x=np.c_[prep.transform(x[train]),a];held_x=np.c_[prep.transform(x[held]),b]
        teacher=learner(c,80,int(seed)+59*fold+17)
        with threadpool_limits(limits=1):teacher.fit(train_x,y[train,1]);prediction[held]=np.maximum(teacher.predict(held_x),1e-6)
        trace.append(dict(fold=fold,teacher_Time_label_rows=len(train),privileged_hold_Iron_rows=len(held),train_hash=ih(train),held_hash=ih(held),Time_label_overlap=0,teacher_iterations=80,teacher_input_width=train_x.shape[1],Iron_center=center,Iron_scale=scale))
    if not np.isfinite(prediction).all():raise ValueError('Incomplete cross-fitted soft targets')
    return prediction,trace
def prefix(student,epochs):
    value=copy.deepcopy(student);value.estimators_=value.estimators_[:epochs].copy();value.n_estimators=int(epochs);value.n_estimators_=int(epochs);value.train_score_=value.train_score_[:epochs].copy();return value
class Model:
    def __init__(self,c,prep,student=None):self.c=c;self.prep=prep;self.student=student
    def predict(self,x,parent):
        guard();p=np.asarray(parent,float).copy()
        if p.shape!=(len(x),2) or not np.isfinite(p).all() or (p<=0).any():raise ValueError('Matched positive parent')
        if self.student is not None:
            with threadpool_limits(limits=1):p[:,1]=np.maximum(self.student.predict(self.prep.transform(x)),1e-6)
        return p
    def save(self,path):
        with open(path,'wb') as stream:pickle.dump(dict(c=self.c,prep=self.prep.__dict__,student=self.student),stream,protocol=5)
    @classmethod
    def load(cls,path):
        guard()
        with open(path,'rb') as stream:v=pickle.load(stream)
        prep=Prep.__new__(Prep);prep.__dict__.update(v['prep']);return cls(v['c'],prep,v['student'])
def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    guard(callback)
    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection XOR ownfit recipe')
    c={**DEFAULTS,**{k:v for k,v in config.items() if k in DEFAULTS}}
    if c['arm'] not in ('observed_iron','zero_privilege') or any(c[k]!=DEFAULTS[k] for k in DEFAULTS if k!='arm'):raise ValueError('Fixed privileged transfer family')
    x=np.asarray(x,float);y=np.asarray(y,float)
    if len(x)<48 or y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any():raise ValueError('Fit target schema')
    if selected_settings is not None:
        if any(c[k]!=selected_settings[k] for k in DEFAULTS) or not 0<=selected_settings['epochs']<=80:raise ValueError('Fixed student prefix')
        budget=int(selected_settings['epochs'])
    else:
        if np.asarray(selection_y).shape!=(len(query_x),2) or not np.isfinite(selection_y).all():raise ValueError('Inner labels')
        budget=80
    prep=Prep(x,list(names));anchor=Model(c,prep);curves=[dict(epoch=0,fit_time_mae_min=float(np.abs(np.asarray(parent)[:,1]-y[:,1]).mean()))]
    if selection_y is not None:curves[0]['selection_time_mae_min']=float(np.abs(np.asarray(query_parent)[:,1]-np.asarray(selection_y)[:,1]).mean())
    chosen=0;best=curves[0].get('selection_time_mae_min',float('inf'));trace=[];full=None;soft=None;model=anchor
    if budget:
        soft,trace=soft_targets(c,x,y,list(names),int(seed),callback);z=prep.transform(x);student=learner(c,budget,int(seed)+103)
        # Exact equal-weight empirical L1 to official Time and cross-fitted softTime.
        # This is two labels per FIT-X, not averaged-target L1 or external data.
        with threadpool_limits(limits=1):student.fit(np.r_[z,z],np.r_[y[:,1],soft],sample_weight=np.full(2*len(x),.5))
        full=Model(c,prep,student);fit_stages=student.staged_predict(z)
        query_stages=student.staged_predict(prep.transform(query_x)) if selection_y is not None else None
        for epoch,fitprediction in enumerate(fit_stages,1):
            guard(callback);fp=np.maximum(fitprediction,1e-6);row=dict(epoch=epoch,fit_time_mae_min=float(np.abs(fp-y[:,1]).mean()),soft_time_mae_min=float(np.abs(fp-soft).mean()),mixed_empirical_L1_min=float((np.abs(fp-y[:,1]).mean()+np.abs(fp-soft).mean())/2))
            if selection_y is not None:
                qp=np.maximum(next(query_stages),1e-6);metric=float(np.abs(qp-np.asarray(selection_y)[:,1]).mean());row['selection_time_mae_min']=metric
                if metric<best-1e-10:best=metric;chosen=epoch
            curves.append(row)
        if selection_y is not None:model=Model(c,prep,prefix(student,chosen)) if chosen else anchor
        else:chosen=budget;model=full
    diagnostics=dict(fit_rows=len(x),teacher_fold_trace=trace,teacher_Time_targets_crossfit=True,teacher_privileged_Iron_only_currentfit=True,worker_query_labels_in_teacher=False,student_inputs_raw_X_only=True,parent_Time_in_training_features=False,Iron_serving_unchanged=True,teacher_soft_MAE_min=None if soft is None else float(np.abs(soft-y[:,1]).mean()),soft_target_sha256=None if soft is None else hashlib.sha256(np.asarray(soft,dtype='<f8').tobytes()).hexdigest(),teacher_native_fits=len(trace),student_native_fits=int(bool(budget)),teacher_iterations_total=80*len(trace),student_iterations=budget,privileged_no_causal_transfer_guarantee=True)
    return dict(model=model,learned_model=full,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),selected_settings={**c,'epochs':chosen},curves=curves,diagnostics=diagnostics)
