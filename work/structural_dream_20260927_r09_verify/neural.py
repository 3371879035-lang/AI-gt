"""Frozen transfer mechanism, assessed on new initialization/split seeds."""
import importlib.util
from pathlib import Path


def load(name,path):
    s=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
    return m


WORK=Path(__file__).resolve().parent.parent
honest=load('_verified_honest',WORK/'structural_dream_20260927_r08_honest/neural.py')
composition=load('_verified_composition',WORK/'feedback_dream_20260927/composition.py')


def validate_recipe(recipe):
    q=dict(recipe);mode=q.pop('verification_mode',None)
    if mode not in ('control','fixed_transfer'):raise ValueError('Unknown verification mode')
    p=honest.validate_recipe(q)
    if p['expert_mode']!='paired_attention':raise ValueError('Frozen paired Attention required')
    p['verification_mode']=mode
    return p


def fit_predict(recipe,X_train,y_train,X_eval,seed=260929,feature_names=None):
    p=validate_recipe(recipe);q={k:v for k,v in p.items() if k!='verification_mode'}
    main,mm=honest.base.main.fit_predict(p['main_recipe'],X_train,y_train,X_eval,seed=seed,feature_names=feature_names)
    if p['verification_mode']=='control':return main,{**mm,'verification_recipe':p}
    paired,pm=honest.fit_predict(q,X_train,y_train,X_eval,seed=seed,feature_names=feature_names)
    pred=composition.transfer(main,paired,pm['main_eval_predictions'])
    train=composition.transfer(mm['train_predictions'],pm['train_predictions'],pm['main_train_predictions'])
    return pred,dict(recipe=p,seed=seed,train_predictions=train,current_main_predictions=main,
        current_main_train_predictions=mm['train_predictions'],
        experts=pm['experts'],current_main_metadata={k:v for k,v in mm.items() if k!='train_predictions'},
        fixed_transfer_coefficient=1.,weights_searched=False,evaluation_labels_used=False,
        evaluation_features_used_for_fitting=False,fit_count=14,
        correction_mae=float(abs(pred[:,1]-main[:,1]).mean()),
        verification='Predeclared new seeds; same previously reused development rows, not an untouched dataset.')
