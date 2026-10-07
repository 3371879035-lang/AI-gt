"""Fail-closed provenance checks for outer-fold evaluation."""
from pathlib import Path
import json
import numpy as np


def validate_outer_ids(fit_ids, validation_ids, n: int) -> bool:
    fit = np.asarray(fit_ids)
    valid = np.asarray(validation_ids)
    if fit.ndim != 1 or valid.ndim != 1:
        raise ValueError('IDs must be one-dimensional')
    if fit.dtype.kind not in 'iu' or valid.dtype.kind not in 'iu':
        raise ValueError('IDs must be integers')
    if set(fit.tolist()) & set(valid.tolist()):
        raise ValueError('training/validation overlap')
    if len(np.unique(fit)) != len(fit) or len(np.unique(valid)) != len(valid):
        raise ValueError('duplicate IDs')
    if sorted(np.r_[fit, valid].tolist()) != list(range(n)):
        raise ValueError('incomplete outer split')
    return True


def validate_fold_trace(folder: str | Path, n: int) -> bool:
    folder = Path(folder)
    with np.load(folder / 'base.npz') as base:
        train, valid = base['tr'], base['va']
    validate_outer_ids(train, valid, n)
    record = json.loads((folder / 'nested_weights.json').read_text())
    fit_ids = record['weight_fit_global_ids']
    check_ids = record['outer_validation_global_ids']
    validate_outer_ids(fit_ids, check_ids, n)
    if list(fit_ids) != train.tolist() or list(check_ids) != valid.tolist():
        raise ValueError('weight provenance differs from outer split')
    inner = json.loads((folder / 'inner_splits.json').read_text())
    covered = []
    for j, split in enumerate(inner):
        it, iv = split['train_global'], split['held_global']
        if set(it) & set(iv) or (set(it) | set(iv)) != set(train.tolist()):
            raise ValueError('invalid inner split')
        if set(it) & set(valid.tolist()) or set(iv) & set(valid.tolist()):
            raise ValueError('inner/outer overlap')
        with np.load(folder / f'nested_components_inner{j}.npz') as z:
            if train[z['iv']].tolist() != iv:
                raise ValueError('component OOF row alignment differs')
        covered.extend(iv)
    if sorted(covered) != sorted(train.tolist()):
        raise ValueError('inner OOF coverage is incomplete or duplicated')
    return True
