"""Train the unchanged Product expert against its fixed deployment composition.

Teachers are nested training-only OOF predictions. Evaluation features are used
only by the final inference call; this API never accepts evaluation labels.
"""
import importlib.util
import math
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
distribution=load('_r22_distribution',HERE/'distribution.py')

def validate_recipe(recipe):
    if not isinstance(recipe,dict) or set(recipe)-{'family','target_scope','mode','fold','base_recipe'}:
        raise ValueError('Unknown recipe fields')
    p=dict(family='deployment_product',target_scope='time',mode='blend_loss',fold=None,base_recipe={})
    p.update(recipe)
    if p['family']!='deployment_product' or p['target_scope']!='time' or p['mode'] not in ('expert','stop_only','blend_loss'):
        raise ValueError('Invalid deployment experiment')
    if p['mode']!='expert' and p['fold'] not in ('dev0','dev1'):
        raise ValueError('Predeclared teacher fold required')
    p['base_recipe']=distribution.validate_recipe(p['base_recipe'])
    if p['base_recipe']['target_scope']!='time' or p['base_recipe']['mode']!='median_mae':
        raise ValueError('Time median expert required')
    if p['mode']!='expert' and p['base_recipe']['inner_fraction']!=.2:
        raise ValueError('Teacher inner split requires 0.2 fraction')
    return p

normalized_loss=distribution.normalized_loss

def fit_predict(recipe,X_train,y_train,X_eval,seed=260927,feature_names=None):
    import torch
    started=time.perf_counter();p=validate_recipe(recipe);base=p['base_recipe']
    if p['mode']=='expert':
        return distribution.fit_predict(base,X_train,y_train,X_eval,seed,feature_names)
    x,y,xe=[np.asarray(a,dtype=np.float64) for a in (X_train,y_train,X_eval)]
    if x.ndim!=2 or xe.ndim!=2 or xe.shape[1]!=x.shape[1] or y.shape!=(len(x),2) or len(x)<30 or not len(xe):
        raise ValueError('Invalid training or query shapes')
    if not all(np.isfinite(a).all() for a in (x,y,xe)) or (y<=0).any():raise ValueError('Invalid finite training data')
    if feature_names is None or len(feature_names)!=x.shape[1] or len(set(feature_names))!=len(feature_names):raise ValueError('Feature identity required')
    if isinstance(seed,(bool,np.bool_)) or not isinstance(seed,(int,np.integer)) or seed<0:raise ValueError('Invalid seed')
    teacher=load('_r22_teacher',HERE.parent/'agent_dream_20260927_v6/teacher.py')
    pack,receipt=teacher.load_pack(REPO,p['fold'],int(seed),x,y,feature_names)
    order=np.random.default_rng(seed).permutation(len(x));nstop=int(math.ceil(.2*len(x)))
    stop_ids,train_ids=order[:nstop],order[nstop:]
    if not np.array_equal(train_ids,pack['inner_fit_idx']) or not np.array_equal(stop_ids,pack['inner_stop_idx']):
        raise ValueError('Teacher inner partition differs')
    if base['input_features'] is not None:
        ids=[list(feature_names).index(n) for n in base['input_features']];x,xe=x[:,ids],xe[:,ids]
    objective='mixture' if p['mode']=='blend_loss' else 'expert'
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        _,inner=distribution._stage(x[train_ids],y[train_ids],[1],base,seed,
            stop_x=x[stop_ids],stop_y=y[stop_ids],teacher_train=pack['inner_fit_oof'][:,None],
            teacher_stop=pack['inner_stop'][:,None],training_objective=objective,selection_objective='mixture')
        infer,final=distribution._stage(x,y,[1],base,seed,epochs=inner['selected_epochs'],
            teacher_train=pack['full_oof'][:,None],training_objective=objective,selection_objective='mixture')
        pred=np.tile(np.median(y,axis=0),(len(xe),1));train=np.tile(np.median(y,axis=0),(len(x),1))
        pred[:,1]=infer(xe)[:,0];train[:,1]=infer(x)[:,0]
    if not np.isfinite(pred).all() or (pred<=0).any():raise FloatingPointError('Invalid prediction')
    final.update(recipe=p,seed=int(seed),family=p['family'],target_scope='time',train_predictions=train,
        inner=inner,inner_train_indices=train_ids.tolist(),inner_stop_indices=stop_ids.tolist(),
        teacher_receipt=receipt,teacher_fit_scope='training-only nested OOF; no outer validation or competition test',
        training_objective=objective,selection_objective='mixture',deployment_weights=[.5,.5],
        structural_change='Same Product architecture; objective and/or stopping reflect fixed half-MDV2 composition',
        evaluation_rows=len(xe),evaluation_labels_used=False,evaluation_features_used_for_fitting=False,
        fit_count=2,network_feature_names=base['input_features'] or list(feature_names),
        loss='normalized absolute error of '+objective,model_weights_saved=False,
        scope_limit='Train predictions are fitted; OOF teachers do not make student training error OOF',
        teacher_shift='OOF teacher trained on fewer rows than deployed teacher; evaluate this approximation',
        runtime_seconds=time.perf_counter()-started)
    return pred,final
