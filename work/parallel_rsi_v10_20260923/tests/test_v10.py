import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import numpy as np
from deploy import combine_v10

def test_combine_v10_preserves_shape_and_positive_values():
    base=np.array([[100.,20.],[200.,30.]])
    time_raw=np.array([22.,28.])
    z35=np.log(np.array([105.,210.]))-.35*np.log(np.array([21.,29.]))
    z50=np.log(np.array([102.,205.]))-.50*np.log(np.array([21.,29.]))
    p=combine_v10(base,time_raw,z35,z50)
    assert p.shape==(2,2)
    assert np.isfinite(p).all() and (p>0).all()
    np.testing.assert_allclose(p[:,1],.25*base[:,1]+.75*time_raw)

def test_new_time_feedback_affects_iron():
    base=np.array([[100.,20.]])
    z35=np.array([np.log(100.)-.35*np.log(20.)])
    z50=np.array([np.log(100.)-.50*np.log(20.)])
    a=combine_v10(base,np.array([20.]),z35,z50)
    b=combine_v10(base,np.array([30.]),z35,z50)
    assert b[0,0] != a[0,0]
