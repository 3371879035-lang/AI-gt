"""Single-variable topology-transfer diagnostic around frozen R14.

Both paths execute both supervised selectors. ``freeze_inner`` discards the
second selector's graph and uses the first-stage topology during the otherwise
unchanged full-data correction refit. Edge identities are experimental learned
associations, not validated mechanisms.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R14_SOURCE = HERE.parent / 'structural_dream_20260927_r14_graph' / 'neural.py'
R14_SHA256 = 'decbabde08cd3a1020d5ac3fead118b803f133aad6c801fe84cf526c091a6346'


def _load_base():
    """Each caller gets a private module; no shared parent globals are edited."""
    if hashlib.sha256(R14_SOURCE.read_bytes()).hexdigest() != R14_SHA256:
        raise RuntimeError('Frozen R14 source changed')
    spec = importlib.util.spec_from_file_location('_r15_private_r14', R14_SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_recipe(recipe):
    if not isinstance(recipe, dict):
        raise TypeError('recipe must be a dictionary')
    q = copy.deepcopy(recipe)
    transfer = q.pop('topology_transfer', 'refit')
    if transfer not in ('refit', 'freeze_inner'):
        raise ValueError('topology_transfer must be refit or freeze_inner')
    p = _load_base().validate_recipe(q)
    if transfer == 'freeze_inner' and (p['mechanism'] != 'residual' or p['graph_mode'] != 'learned'):
        raise ValueError('freeze_inner is defined only for the learned residual graph')
    return {**p, 'topology_transfer': transfer}


def fit_predict(recipe, X_train, y_train, X_eval, seed=260927, feature_names=None):
    p = validate_recipe(recipe)
    transfer = p['topology_transfer']
    parent_recipe = {k: v for k, v in p.items() if k != 'topology_transfer'}
    base = _load_base()
    selector = base._select_edges
    selections = []
    effective_inner_edges = None

    def select(x_scaled, y, anchor, q, stage_seed, original_indices, gain):
        nonlocal effective_inner_edges
        # Always run the original selector first, including the final selector
        # whose result the child will discard. Inputs and RNG match the control.
        edges, record = selector(x_scaled, y, anchor, q, stage_seed, original_indices, gain)
        selections.append(copy.deepcopy(record))
        if len(selections) == 1:
            effective_inner_edges = copy.deepcopy(edges)
            return edges, record
        if len(selections) != 2:
            raise RuntimeError('Frozen R14 selector stage count changed')
        if transfer == 'refit':
            return edges, record
        if sorted(np.asarray(original_indices).tolist()) != list(range(len(X_train))):
            raise RuntimeError('Expected final selector on all supplied training rows')
        source = copy.deepcopy(selections[0])
        source.update(selection_rule='reuse inner-training topology; final selector executed then discarded',
            effective_graph_source='inner_training_selector',
            record_semantics='Effective topology source; actual executed costs are reported separately')
        return copy.deepcopy(effective_inner_edges), source

    base._select_edges = select
    try:
        prediction, meta = base.fit_predict(parent_recipe, X_train, y_train, X_eval,
                                           seed=seed, feature_names=feature_names)
    finally:
        base._select_edges = selector

    residual = p['mechanism'] == 'residual'
    if residual and len(selections) != 2:
        raise RuntimeError('Expected exactly the inner and full-data selectors')
    if residual:
        if selections[0]['training_indices'] != meta['inner_train_indices']:
            raise RuntimeError('Inner topology was not fitted on the exact inner-fit rows')
        source_ids = meta['graph_selection']['training_indices']
        if transfer == 'freeze_inner':
            if meta['selected_edges'] != meta['inner']['selected_edges']:
                raise RuntimeError('Effective topology changed during final correction refit')
            if set(source_ids).intersection(meta['inner_stop_indices']):
                raise RuntimeError('Stopping rows reached the effective graph selector')
        if meta['main']['main_training_indices'] != list(range(len(X_train))):
            raise RuntimeError('Final Product main did not refit all training rows')
        if meta['residual_selected_epochs'] != meta['inner']['residual_selected_epochs']:
            raise RuntimeError('Selected correction epoch changed')
    else:
        source_ids = []

    meta.update(recipe=p, topology_transfer=transfer, r14_source_sha256=R14_SHA256,
        physical_parent=f'learned_{int(seed)}' if residual and p['graph_mode']=='learned' else None,
        effective_graph_source=('inner_training_selector' if transfer=='freeze_inner' else
                                'full_training_selector') if residual else 'none',
        source_graph_training_indices=copy.deepcopy(source_ids),
        discarded_final_graph_selection=copy.deepcopy(selections[1]) if transfer=='freeze_inner' else None,
        final_graph_refit_on_all_training_rows=bool(residual and transfer=='refit'),
        final_selector_executed_on_all_training_rows=residual,
        selector_optimizer_steps_executed=sum(r['optimizer_steps'] for r in selections),
        selector_runtime_seconds_executed=sum(r['runtime_seconds'] for r in selections),
        executed_selector_costs=[dict(stage=name, optimizer_steps=r['optimizer_steps'],
            runtime_seconds=r['runtime_seconds'], state_sha256=r['state_sha256'],
            effective_for_final_graph=(name=='inner' if transfer=='freeze_inner' else name=='final'))
            for name, r in zip(('inner', 'final'), selections)],
        graph_edges_validated=False,
        compute_matching='same selectors, teacher fits, correction epoch and capacity; final effective topology differs')
    return prediction, meta
