import numpy as np
from core import write_submission
from pipeline import check_output,save_bundle,load_bundle
from models import fit_model,predict_model,feature_selection

def test_native_model_roundtrip(tmp_path):
    rng=np.random.default_rng(7);x=rng.normal(size=(40,3)).astype('float32')
    y=np.column_stack([500+20*x[:,0],120+5*x[:,1]])
    cfg=dict(kind='cat',loss='MAE',iterations=5,depth=2,history=True,target_mode='rate')
    b=fit_model(x,y,np.arange(40.),['spout_no','a','b'],cfg,seed=42)
    before=predict_model(b,x)
    info=save_bundle(b,tmp_path,'small');after=predict_model(load_bundle(info,tmp_path),x)
    np.testing.assert_allclose(before,after,rtol=0,atol=1e-10)
    assert np.isfinite(after).all() and (after>0).all()

def test_output_validated_independently(tmp_path):
    path=tmp_path/'result.csv';write_submission(path,['a','b'],np.ones((2,2)))
    result=check_output(path,['a','b'])
    assert result['row_count']==2 and result['exact_test_id_order']
    import pytest
    with pytest.raises(ValueError):check_output(path,['a','c'])

def test_compact_selection_excludes_identifier_and_unused_features():
    names=['spout_no','year_sin','op_air_volume_last','op_air_volume_std6h','op_air_volume_mean24h','hist_same_28d_iron_median']
    idx=feature_selection(names,{'compact':True,'history':True})
    assert [names[i] for i in idx]==['spout_no','op_air_volume_last','op_air_volume_mean24h','hist_same_28d_iron_median']
