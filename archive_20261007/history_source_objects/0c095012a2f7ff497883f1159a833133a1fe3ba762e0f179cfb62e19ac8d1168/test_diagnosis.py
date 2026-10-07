import importlib.util
from pathlib import Path
import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('v8_diagnosis',Path(__file__).with_name('diagnosis.py'))
d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)

def test_component_mixture_and_shape_are_checked():
    c={'v20y':np.full((8,2),10.),'residual':np.full((8,2),14.),
       'product_260927':np.full((8,2),12.),'product_260928':np.full((8,2),16.)}
    c['mdv2']=np.column_stack([np.full(8,10.),np.full(8,11.)])
    c['final']=np.column_stack([np.full(8,10.),np.full(8,12.5)])
    d.check_components(c)
    c['final'][0,1]+=1
    with pytest.raises(ValueError,match='mixture'):d.check_components(c)

def test_support_transform_is_fit_only_and_query_batch_invariant():
    fit=np.arange(30.).reshape(10,3)
    q=np.array([[5.,6.,7.]])
    a=d.support(fit,q)
    b=d.support(fit,np.concatenate([q,[[1e9,-1e9,1e9]]]))
    for key in a:np.testing.assert_array_equal(a[key],b[key][:1])

def test_oof_coverage_excludes_query_rows_and_requires_full_coverage():
    x=np.arange(36.).reshape(12,3)
    jobs=[{'fit_idx':list(range(4,12)),'query_idx':list(range(4))},
          {'fit_idx':list(range(4))+list(range(8,12)),'query_idx':list(range(4,8))},
          {'fit_idx':list(range(8)),'query_idx':list(range(8,12))}]
    assert len(d.oof_support(x,jobs)['nearest_distance'])==12
    with pytest.raises(ValueError):d.oof_support(x,jobs[:-1])
    jobs[0]['fit_idx'].append(0)
    with pytest.raises(ValueError):d.oof_support(x,jobs)
