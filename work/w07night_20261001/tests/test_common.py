import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

def _components(parent,x):
    p=np.asarray(parent,float);x=np.asarray(x,float)
    d1=.02*np.tanh(x[:,0]);d2=.015*np.tanh(x[:,1]);d3=-(.35*d1+.15*d2)/.5
    return p[:,None]*(1+np.column_stack([d1,d2,d3]))

def test_common_parent_fallback(tmp_path):
    from model import fit_common,evaluate_common,save_common,load_common
    rng=np.random.default_rng(23)
    x=rng.normal(size=(72,8));p=np.ones(72)*100;c=_components(p,x)
    groups=[[0,1],[2,3],[4,5],[6,7]]
    cfg={'ridge':20.0,'alpha_grid':[0.0,0.25,0.5,1.0],'correction_cap':0.04}
    state=fit_common(x[:48],p[:48],p[:48],c[:48],groups,cfg,stop=(x[48:60],p[48:60],p[48:60],c[48:60]))
    assert state['alpha']==0.0
    q,a=evaluate_common(state,x[60:],p[60:],c[60:])
    assert np.array_equal(q,p[60:])
    path=tmp_path/'common.json';save_common(path,state)
    q2,a2=evaluate_common(load_common(path),x[60:],p[60:],c[60:])
    assert np.array_equal(q,q2)
    assert np.array_equal(a['correction'],a2['correction'])
