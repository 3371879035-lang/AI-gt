import importlib.util
from pathlib import Path
import numpy as np
import pytest

s=importlib.util.spec_from_file_location('size_check',Path(__file__).with_name('size_check.py'))
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)


def test_reference_alignment_and_iron_only_replacement():
    fold={'train':[0,1,2],'nested_small_train':[0,2],'valid':[3,4]}
    a={'train':np.array([0,2]),'valid':np.array([3,4]),'mdv2':np.array([[10.,20.],[30.,40.]]),
       'product_260927':np.array([[999.,22.],[999.,42.]]),'product_260928':np.array([[999.,24.],[999.,44.]])}
    b=m.reference(a,fold,'small')
    np.testing.assert_array_equal(b,[[10,21.5],[30,41.5]])
    p=m.iron_only(b,np.array([[11.,-999.],[31.,-999.]]))
    np.testing.assert_array_equal(p,[[11,21.5],[31,41.5]])
    a['valid']=np.array([4,3])
    with pytest.raises(ValueError):m.reference(a,fold,'small')
