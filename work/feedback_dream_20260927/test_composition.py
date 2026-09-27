import importlib.util
from pathlib import Path
import numpy as np
import pytest

s=importlib.util.spec_from_file_location('transfer_test',Path(__file__).with_name('composition.py'))
c=importlib.util.module_from_spec(s);s.loader.exec_module(c)


def test_identity_and_iron_untouched():
    x=np.array([[50.,100.],[70.,90.]])
    np.testing.assert_array_equal(c.transfer(x,x,x),x)
    p=x+3
    o=c.transfer(x,p,x)
    np.testing.assert_array_equal(o[:,0],x[:,0])
    np.testing.assert_array_equal(o[:,1],x[:,1]+3)


def test_no_silent_clipping_or_weight_optimization():
    with pytest.raises(ValueError):c.transfer([[1.,1.]],[[1.,2.]],[[1.,4.]])
    with pytest.raises(ValueError):c.transfer([[1.,1.]],[[1.,np.nan]],[[1.,1.]])
