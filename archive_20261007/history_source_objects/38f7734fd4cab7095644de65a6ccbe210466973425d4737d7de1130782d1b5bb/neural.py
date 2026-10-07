"""Project an existing sparse Attention correction onto anchored interactions.

This is a structural child of R14, not a new independent-origin predictor.
Frozen Product, OOF supervision, learned graph, stopping and budgets are retained.
"""
import importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('_r21_graph',HERE.parent/'structural_dream_20260927_r14_graph/neural.py')
graph=importlib.util.module_from_spec(s);s.loader.exec_module(graph)

def validate_recipe(recipe):
    if not isinstance(recipe,dict) or set(recipe)-{'family','target_scope','projected','base_recipe'}:raise ValueError('Unknown recipe field')
    p=dict(family='interaction_only_attention',target_scope='time',projected=True,base_recipe=dict(graph_mode='learned'))
    p.update(recipe)
    if p['family']!='interaction_only_attention' or p['target_scope']!='time' or type(p['projected']) is not bool:raise ValueError('Invalid mechanism')
    p['base_recipe']=graph.validate_recipe(p['base_recipe'])
    if p['base_recipe']['graph_mode']!='learned' or p['base_recipe']['mechanism']!='residual':raise ValueError('Frozen learned-graph parent required')
    return p

def project_interactions(base,features):
    import torch
    from torch import nn
    class Projected(nn.Module):
        def __init__(self):
            super().__init__();self.base=base
            self.register_buffer('axes',torch.eye(features))
        def forward(self,x):
            axis_values=x[:,None,:]*self.axes[None,:,:]
            axis_outputs=self.base(axis_values.reshape(-1,features)).reshape(len(x),features,1)
            at_zero=self.base(torch.zeros_like(x[:1]))
            return self.base(x)-axis_outputs.sum(1)+(features-1)*at_zero
    return Projected()

def fit_predict(recipe,X_train,y_train,X_eval,seed=260927,feature_names=None):
    p=validate_recipe(recipe);original=graph._attention
    def build(feature_count,b,local_seed,edges,*,soft=False):
        base=original(feature_count,b,local_seed,edges,soft=soft)
        # Do not change graph learning: isolate only the final correction space.
        return project_interactions(base,feature_count) if p['projected'] and not soft else base
    graph._attention=build
    try:pred,meta=graph.fit_predict(p['base_recipe'],X_train,y_train,X_eval,seed,feature_names)
    finally:graph._attention=original
    meta.update(recipe=p,projection_enabled=p['projected'],
        structural_change='g(x) - sum_j g(x_j e_j) + (d-1)g(0); removes anchored constant/univariate effects only',
        projection_not_statistical_orthogonality=True,
        limitation='Pair effects may still overlap Product. Extra evaluations increase compute; parameter count is unchanged.')
    return pred,meta
