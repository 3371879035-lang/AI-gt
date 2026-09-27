"""A single declared additive correction transfer; no fitted weight or labels."""
import numpy as np


def transfer(current_expert, paired_expert, paired_main):
    current,paired,main=[np.asarray(a,float) for a in (current_expert,paired_expert,paired_main)]
    if current.shape!=paired.shape or current.shape!=main.shape or current.ndim!=2 or current.shape[1]!=2:
        raise ValueError('Matching Nx2 expert predictions required')
    if not all(np.isfinite(a).all() and (a>0).all() for a in (current,paired,main)):
        raise ValueError('Positive finite inputs required')
    out=current.copy()
    out[:,1]=current[:,1]+(paired[:,1]-main[:,1])
    if not np.isfinite(out).all() or (out<=0).any():
        raise ValueError('Invalid un-clipped transfer; do not silently change this rule')
    return out
