import importlib.util
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parents[1]
s=importlib.util.spec_from_file_location("afternoon_tested",HERE/"afternoon.py")
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)

def test_common_error_shapes_and_finite():
    rng=np.random.default_rng(1);n=80
    names=list(m.PRODUCT_FEATURES)+["x"+str(i) for i in range(12)]
    x=rng.normal(size=(n,len(names)))
    base=100+2*rng.normal(size=n)
    experts=np.column_stack([base*(1+.01*rng.normal(size=n)) for _ in range(6)])
    mdv2=base*(1+.01*rng.normal(size=n))
    c=np.column_stack([mdv2,experts])
    y=base*np.exp(.01*x[:,0])
    p,b,st,meta=m.fit_common_error(x,y,names,c)
    assert p.shape==(n,) and np.isfinite(p).all() and (p>0).all()
    q,corr=m.apply_common_error(x,names,c,b,st)
    assert np.allclose(p,q) and np.max(np.abs(corr))<=.0500001
    assert meta["parameters"]==14

def test_alpha_has_exact_fallback():
    y=np.array([10.,20.,30.,40.])
    a,meta=m._alpha(y,y*1.1,y)
    assert a==0.0
    assert meta["candidate_wmape"]==meta["parent_wmape"]

def test_design_does_not_use_extra_columns():
    rng=np.random.default_rng(2);names=list(m.PRODUCT_FEATURES)+["junk"]
    x=rng.normal(size=(20,len(names)));A,st=m._design(x,names)
    x2=x.copy();x2[:,-1]+=10000
    B,_=m._design(x2,names,st)
    assert np.array_equal(A,B)
