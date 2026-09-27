import numpy as np
import pytest
from run import map_prediction, delta

def test_target_specialist_preserves_other_column_exactly():
    base=np.array([[200.,80.],[220.,90.]])
    raw=np.array([[205.,100.],[210.,70.]])
    mapped=map_prediction(base,raw,{'mix':1.5,'target_scope':'iron'})
    np.testing.assert_array_equal(mapped[:,1],base[:,1])
    np.testing.assert_array_equal(mapped[:,0],[207.5,205.])
    np.testing.assert_array_equal(base,[[200,80],[220,90]])

def test_fresh_origin_can_be_independent_of_champion():
    raw=np.array([[3.,4.]])
    np.testing.assert_array_equal(map_prediction(np.array([[90.,90.]]),raw,{'mix':1.,'target_scope':'both'}),raw)

def test_inert_and_invalid_mapping_rejected():
    for mix in (0,-1,float('nan')):
        with pytest.raises(ValueError): map_prediction(np.ones((2,2)),np.ones((2,2)),{'mix':mix})
    with pytest.raises(ValueError):map_prediction(np.ones((2,2))*10,np.ones((2,2)),{'mix':2})

def test_vector_matches_official_metric_and_exposes_specialist():
    y=np.array([[100.,100.],[100.,100.]])
    base=y+10; candidate=np.array([[100.,130.],[100.,130.]])
    gains,score=delta(y,base,candidate)
    assert gains['delta_iron']==5
    assert gains['delta_time']==pytest.approx(-10)
    assert gains['delta_score']==pytest.approx(-5)
    assert score['score']==85
