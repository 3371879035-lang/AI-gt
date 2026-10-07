"""Owned CPU/stdlib adaptation of MetaBalance's per-parameter norm EMA.

Author reference: facebookresearch/MetaBalance commit1c342a99e09ec3b465d95f46e0e1b5c4d86deb94,
metabalance.py, defaults relax=.7 and beta=.9. Research algorithm adaptation,
not author's original implementation. No import-time RNG reset, CUDA, IO,
query labels, global statistics or task-private gradient scaling.
"""
import math
BETA=.9
RELAX=.7


def update_coefficients(state, norms):
    """norms maps each shared parameter name to (main_norm, auxiliary_norm).

    Update both task EMAs once per minibatch. Return 1-r+r*EMA_main/EMA_aux.
    An exactly zero auxiliary EMA gets coefficient1 (its current gradient is
    also zero), avoiding the author's 0/0 case without a tuning epsilon.
    State is committed only after every value and coefficient validates.
    """
    if state and set(state)!=set(norms):raise ValueError('Shared parameter schema drift')
    staged={};result={}
    for name,(main,aux) in norms.items():
        if not isinstance(name,str) or not name:raise ValueError('Parameter name')
        main=float(main);aux=float(aux)
        if not math.isfinite(main) or not math.isfinite(aux) or main<0 or aux<0:raise ValueError('Finite nonnegative gradient norms')
        previous=state.get(name,[0.,0.])
        if len(previous)!=2 or any(not math.isfinite(float(x)) or float(x)<0 for x in previous):raise ValueError('Invalid ownfit EMA state')
        m=BETA*previous[0]+(1-BETA)*main
        a=BETA*previous[1]+(1-BETA)*aux
        coefficient=1. if a==0 else (1-RELAX)+RELAX*m/a
        if not math.isfinite(coefficient):raise FloatingPointError('Gradient coefficient overflow')
        staged[name]=[m,a];result[name]=coefficient
    state.clear();state.update(staged)
    return result
