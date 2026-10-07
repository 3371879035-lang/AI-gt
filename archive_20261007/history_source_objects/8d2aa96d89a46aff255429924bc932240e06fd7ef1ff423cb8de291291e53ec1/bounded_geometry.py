"""Identical rowwise context geometry with bounded temporary RAM."""
import importlib
import numpy as np
def configure():
    modules=[importlib.import_module(n) for n in ('pair_model','local_context_model','task_context_model','joint_row_model','sensitivity_context_model')]
    if getattr(modules[0],'_full_export_bounded',False):return
    original=modules[0].neighbors
    def neighbors(q,m,k):
        pieces=[original(q[a:a+64],m,k) for a in range(0,len(q),64)]
        return tuple(np.concatenate([p[i] for p in pieces]) for i in (0,1))
    for module in modules:
        if hasattr(module,'neighbors'):module.neighbors=neighbors
    sens=modules[-1];old=sens.selection
    def selection(q,s,qj,sj,scale,geometry):
        return np.concatenate([old(q[a:a+32],s,qj[a:a+32],sj,scale,geometry) for a in range(0,len(q),32)])
    sens.selection=selection;modules[0]._full_export_bounded=True
