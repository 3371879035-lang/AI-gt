import importlib.util
from pathlib import Path
import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('scale_research',Path(__file__).with_name('research.py'))
r=importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)

def test_nested_same_validation_and_no_overlap():
    f={'train':[0,1,2,3], 'nested_small_train':[0,2], 'valid':[4,5]}
    assert r.rows_for_size(f,'small')==([0,2],[4,5])
    assert r.rows_for_size(f,'full')==([0,1,2,3],[4,5])
    with pytest.raises(ValueError): r.rows_for_size({**f,'nested_small_train':[4]},'small')
    with pytest.raises(ValueError): r.rows_for_size({**f,'valid':[3]},'full')

def test_fixed_mdv2_and_deployment():
    parent=np.array([[100.,20.],[120.,24.]])
    residual=np.array([[999.,40.],[999.,44.]])
    b=r.mdv2_map(parent,residual)
    np.testing.assert_array_equal(b,[[100.,25.],[120.,29.]])
    np.testing.assert_array_equal(r.deploy(b,np.array([[8.,35.],[9.,39.]])),[[100.,30.],[120.,34.]])

def test_complete_mdv2_refit_receives_only_selected_rows():
    import pandas as pd
    d=pd.DataFrame({'x':range(6),'tap_iron':[100.]*6,'tap_time_len':[20.]*6})
    calls=[]
    class Main:
        def fit(self,df): calls.append(('main',df.index.tolist())); return self
        def predict(self,df):
            assert 'tap_time_len' not in df
            return np.tile([100.,20.],(len(df),1))
    def residual(recipe,x,y,xe,**kw):
        calls.append(('residual',x[:,0].tolist()))
        return np.tile([100.,24.],(len(xe),1)),{'fitted':True}
    pred,_=r.fresh_mdv2(d,[0,2,3],[4,5],['x'],{},Main,residual)
    assert calls==[('main',[0,2,3]),('residual',[0.,2.,3.])]
    np.testing.assert_array_equal(pred,[[100.,21.],[100.,21.]])
