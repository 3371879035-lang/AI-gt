import csv
import numpy as np
import pytest
from core import metrics, asof_indices, opening_features, permitted_history, write_submission

def test_metric_exact():
    y=np.array([[100.,10.],[200.,20.]])
    p=np.array([[110.,12.],[190.,18.]])
    r=metrics(y,p)
    assert r['score']==pytest.approx(90.)
    assert r['wmape_iron']==pytest.approx(20/300)
    assert r['wmape_time']==pytest.approx(4/30)

def test_metric_floor_and_bad_input():
    assert metrics(np.ones((2,2)),np.ones((2,2))*10)['score']==0
    with pytest.raises(ValueError): metrics(np.ones((2,2)),np.array([[np.nan,1],[1,1]]))

def test_asof_no_future_and_inclusive_boundary():
    np.testing.assert_array_equal(asof_indices(np.array([10.,20.,30.]),np.array([1.,10.,29.,30.])),[-1,0,1,2])

def test_openings_ignore_current_and_future():
    times=np.array([0.,120.,240.,500.]); spouts=np.array([1,2,1,2]); taps=np.array([1,2,3,4])
    a,n=opening_features(np.array([240.]),np.array([1]),times,spouts,taps)
    b,_=opening_features(np.array([240.]),np.array([1]),times[:3],spouts[:3],taps[:3])
    np.testing.assert_allclose(a,b,equal_nan=True)
    assert a[0,n.index('gap_prev_min')]==pytest.approx(2)
    assert a[0,n.index('gap_same_spout_min')]==pytest.approx(4)

def test_history_requires_end_before_cutoff():
    # A record can begin before cutoff yet only finish later.
    mask=permitted_history(np.array([10.,20.,30.]),np.array([19.,29.,40.]),25.)
    np.testing.assert_array_equal(mask,[True,False,False])

def test_submission(tmp_path):
    path=tmp_path/'result.csv'; ids=['BF4_1','BF4_2']
    write_submission(path,ids,np.array([[510.2,110.1],[400.,100.]]))
    rows=list(csv.DictReader(path.open(encoding='utf-8')))
    assert list(rows[0])==['sample_id','pred_tap_iron','pred_tap_time_len']
    assert [r['sample_id'] for r in rows]==ids
    with pytest.raises(ValueError): write_submission(path,['a','a'],np.ones((2,2)))
    with pytest.raises(ValueError): write_submission(path,ids,np.zeros((2,2)))
