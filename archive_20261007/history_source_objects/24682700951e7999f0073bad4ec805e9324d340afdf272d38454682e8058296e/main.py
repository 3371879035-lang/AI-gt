"""Joint-target OOB forest cascade versus fixed-zero representation control.
Architecture inspired by author DF21; no external package, weights or data.
"""
import ctypes,json,pathlib,pickle
def free():
    class S(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','avail','page','availpage','virt','availvirt','extended')]
    s=S();s.length=ctypes.sizeof(s);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s));return s.avail/2**30
if free()<5.9:raise MemoryError('Preimport RAM5.9')
import numpy as np
from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor
from threadpoolctl import threadpool_limits
NATIVE=threadpool_limits(limits=1)
DEFAULTS=dict(arm='cascade',max_layers=3,trees_per_forest=64,max_depth=10,min_samples_leaf=8,max_features=.8)
def guard(callback=None):
    if free()<5:raise MemoryError('Reserve5GiB')
    if callback:callback()
class Prep:
    def __init__(self,x,names):
        self.names=list(names);self.cat=names.index('spout_no');self.numeric=[i for i in range(len(names)) if i!=self.cat]
        self.center=np.nanmedian(np.where(np.isfinite(x),x,np.nan),axis=0);self.center=np.where(np.isfinite(self.center),self.center,0.)
        filled=np.where(np.isfinite(x),x,self.center);self.scale=np.maximum(filled[:,self.numeric].std(0),1e-6);self.levels=sorted(set(filled[:,self.cat].tolist()))
    def transform(self,x):
        x=np.asarray(x,float);filled=np.where(np.isfinite(x),x,self.center);num=(filled[:,self.numeric]-self.center[self.numeric])/self.scale
        categories=np.column_stack([filled[:,self.cat]==v for v in self.levels]);return np.c_[num,categories,~categories.any(1)]
def oob_counts(forest,rows):
    counts=np.zeros(rows,dtype=int)
    for sampled in forest.estimators_samples_:
        held=np.ones(rows,bool);held[np.unique(sampled)]=False;counts+=held
    if not np.all(counts>0):raise ValueError('OOB feature contains unobserved row; no label-filled fallback')
    return counts
def make_forest(kind,c,seed):
    cls=RandomForestRegressor if kind=='rf' else ExtraTreesRegressor
    return cls(n_estimators=c['trees_per_forest'],criterion='absolute_error',max_depth=c['max_depth'],min_samples_leaf=c['min_samples_leaf'],max_features=c['max_features'],bootstrap=True,oob_score=True,random_state=int(seed),n_jobs=1)
class Model:
    def __init__(self,c,prep,layers,center,scale):self.c=c;self.prep=prep;self.layers=layers;self.center=center;self.scale=scale
    def predict(self,x,parent):
        guard();parent=np.asarray(parent,float);out=parent.copy()
        if parent.shape!=(len(x),2) or not np.isfinite(parent).all() or (parent<=0).any():raise ValueError('Finite positive parent')
        if not self.layers:return out
        raw=self.prep.transform(x);aug=np.zeros((len(x),4))
        with threadpool_limits(limits=1):
            for layer in self.layers:
                guard();features=np.c_[raw,aug if self.c['arm']=='cascade' else np.zeros_like(aug)]
                pred=[forest.predict(features) for forest in layer];aug=np.column_stack(pred)
        normalized=(pred[0][:,1]+pred[1][:,1])/2
        out[:,1]=np.maximum(self.center[1]+self.scale[1]*normalized,1e-6);return out
    def save(self,path):
        with open(path,'wb') as stream:pickle.dump(dict(c=self.c,prep=self.prep.__dict__,layers=self.layers,center=self.center,scale=self.scale),stream,protocol=5)
    @classmethod
    def load(cls,path):
        guard()
        # Only own trusted artifact; source-specific Model/Prep objects not pickled.
        with open(path,'rb') as stream:value=pickle.load(stream)
        prep=Prep.__new__(Prep);prep.__dict__.update(value['prep']);return cls(value['c'],prep,value['layers'],value['center'],value['scale'])
def fit_predict(config,x,y,parent,query_x,query_parent,names,seed,selection_y=None,selected_settings=None,callback=None):
    guard(callback)
    if (selection_y is None)==(selected_settings is None):raise ValueError('Selection XOR ownfit settings')
    c={**DEFAULTS,**{k:v for k,v in config.items() if k in DEFAULTS}}
    if c['arm'] not in ('cascade','zero_features'):raise ValueError('Arm')
    if any(c[k]!=DEFAULTS[k] for k in DEFAULTS if k!='arm'):raise ValueError('Fixed cascade recipe')
    x=np.asarray(x,float);y=np.asarray(y,float)
    if len(x)<32 or y.shape!=(len(x),2) or not np.isfinite(y).all() or (y<=0).any():raise ValueError('Fit target layout')
    if selected_settings is not None:
        if any(c[k]!=selected_settings[k] for k in DEFAULTS) or not 0<=selected_settings['epochs']<=3:raise ValueError('Fixed ownfit recipe')
        budget=int(selected_settings['epochs'])
    else:
        if np.asarray(selection_y).shape!=(len(query_x),2) or not np.isfinite(selection_y).all():raise ValueError('Inner labels')
        budget=3
    prep=Prep(x,list(names));z=prep.transform(x);center=y.mean(0);scale=np.maximum(y.std(0),1e-6);target=(y-center)/scale
    layers=[];aug=np.zeros((len(x),4));curves=[];traces=[];best=float('inf');chosen_layers=[];chosen=0
    for epoch in range(budget+1):
        guard(callback)
        if epoch:
            features=np.c_[z,aug if c['arm']=='cascade' else np.zeros_like(aug)];layer=[];oob=[];counts=[]
            for ordinal,kind in enumerate(('rf','et')):
                guard(callback);forest=make_forest(kind,c,int(seed)+1009*epoch+53*ordinal)
                with threadpool_limits(limits=1):forest.fit(features,target)
                count=oob_counts(forest,len(x));value=forest.oob_prediction_
                if value.shape!=(len(x),2) or not np.isfinite(value).all():raise ValueError('OOB joint feature layout')
                layer.append(forest);oob.append(value);counts.append(dict(minimum=int(count.min()),maximum=int(count.max()),mean=float(count.mean())))
            layers.append(layer);aug=np.column_stack(oob);traces.append(dict(layer=epoch,forest_tree_counts=[len(v.estimators_) for v in layer],feature_width=features.shape[1],augmentation_std=aug.std(0).tolist(),oob_tree_counts=counts,joint_oob_time_mae_min=float(np.abs(center[1]+scale[1]*(oob[0][:,1]+oob[1][:,1])/2-y[:,1]).mean()),oob_is_not_full_pipeline_crossfit=True))
        model=Model(c,prep,layers,center,scale);row=dict(epoch=epoch,fit_time_mae_min=float(np.abs(model.predict(x,parent)[:,1]-y[:,1]).mean()))
        if selection_y is not None:
            metric=float(np.abs(model.predict(query_x,query_parent)[:,1]-np.asarray(selection_y)[:,1]).mean());row['selection_time_mae_min']=metric
            if metric<best-1e-10:best=metric;chosen=epoch;chosen_layers=list(layers)
        curves.append(row)
    if selection_y is not None:model=Model(c,prep,chosen_layers,center,scale)
    else:chosen=budget
    return dict(model=model,prediction=model.predict(query_x,query_parent),train_prediction=model.predict(x,parent),selected_settings={**c,'epochs':chosen},curves=curves,diagnostics=dict(fit_rows=len(x),layers_trained=budget,selected_layers=chosen,layer_trace=traces,teacher_used=False,query_labels_in_fit=False,fit_predecessors='direct OOB excluding inbag tree samples; not full-pipeline label exclusion',serving_predecessors='alltrees predictions',joint_target_supervision=['Iron','Time'],Iron_serving_unchanged=True,full_DF21_reproduction=False))
