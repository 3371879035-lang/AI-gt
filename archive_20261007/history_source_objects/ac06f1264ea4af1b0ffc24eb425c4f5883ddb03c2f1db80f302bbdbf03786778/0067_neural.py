"""Explicit family routing; no search, no evaluation-label input."""
import importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parent

def module(family):
    paths={'relations':'relations.py','max_affine':'max_affine.py','support_projection':'support.py'}
    if family not in paths:raise ValueError('Unknown structural family')
    s=importlib.util.spec_from_file_location('_r23_'+family,HERE/paths[family]);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def validate_recipe(recipe):
    if not isinstance(recipe,dict) or set(recipe)-{'family','target_scope','base_recipe'}:raise ValueError('Unknown recipe fields')
    family=recipe.get('family');m=module(family);base=m.validate_recipe(recipe.get('base_recipe',{}))
    scope=base['target_scope']
    if recipe.get('target_scope',scope)!=scope:raise ValueError('Target scope mismatch')
    return dict(family=family,target_scope=scope,base_recipe=base)

def fit_predict(recipe,X_train,y_train,X_eval,seed=260927,feature_names=None):
    p=validate_recipe(recipe)
    return module(p['family']).fit_predict(p['base_recipe'],X_train,y_train,X_eval,seed,feature_names)
