from pathlib import Path
import csv, io, zipfile
import numpy as np
import pytest
from v20y_model import combine, validate_prediction, compare
ROOT=Path(__file__).resolve().parents[1]

def test_combination_is_iron_only():
    e=np.array([[100.,20.],[300.,40.]])
    a=np.array([[104.,99.],[298.,88.]])
    expected=np.array([[110.,20.],[295.,40.]])
    np.testing.assert_array_equal(combine(e,a),expected)
    np.testing.assert_array_equal(e,[[100.,20.],[300.,40.]])

def test_time_change_in_v19a_is_ignored():
    e=np.array([[100.,20.]])
    a=np.array([[101.,1.]])
    b=np.array([[101.,10000.]])
    np.testing.assert_array_equal(combine(e,a),combine(e,b))

@pytest.mark.parametrize('ids,p',[
    (['a','a'],[[1,1],[2,2]]),
    ([''],[[1,1]]),
    (['a'],[[float('nan'),1]]),
    (['a'],[[float('inf'),1]]),
    (['a'],[[0,1]]),
    (['a'],[[-1,1]]),
    (['a'],[[1,1],[2,2]]),
    (['a'],[1,2]),
])
def test_invalid_submission_rejected(ids,p):
    with pytest.raises(ValueError):validate_prediction(ids,p)

def test_valid_predictions():
    assert validate_prediction(['a'],[[1,2]]) is True

def test_compare_aligns_by_id_and_checks_values():
    cols=['sample_id','pred_tap_iron','pred_tap_time_len']
    ref=[dict(zip(cols,['a','10','5'])),dict(zip(cols,['b','20','7']))]
    gen=[ref[1],ref[0]]
    result=compare(ref,gen)
    assert result['max_abs_difference']==0
    assert result['order_equal'] is False
    with pytest.raises(ValueError):compare(ref,[ref[0],ref[0]])
    with pytest.raises(ValueError):compare(ref,[{**ref[0],'pred_tap_iron':'10.0001'},ref[1]])

def test_fitted_model_reproduces_without_reference_lookup():
    import joblib
    from v20y_model import read_test, read_rows
    mp=ROOT/'models_ci/pipeline.joblib'
    if not mp.exists():mp=ROOT/'models/pipeline.joblib'
    model=joblib.load(mp);q=read_test(ROOT/'data');pred=model.predict(q)
    ref=read_rows(ROOT/'submission/result.csv')
    expected=np.array([[float(x[k]) for k in ['pred_tap_iron','pred_tap_time_len']] for x in ref])
    np.testing.assert_allclose(pred,expected,rtol=0,atol=1e-8)
    renamed=q.copy();renamed['sample_id']=['other_'+str(i) for i in range(len(q))]
    np.testing.assert_array_equal(model.predict(renamed),pred)
    pert=q.iloc[:1].copy();pert['air_volume']*=1.01
    assert np.max(abs(model.predict(pert)-pred[:1]))>0.01
    np.testing.assert_allclose(model.predict(q.iloc[:1]),pred[:1],rtol=0,atol=1e-8)

def test_exact_zip_is_readable_and_equal():
    with zipfile.ZipFile(ROOT/'submission/submission.zip') as z:
        assert z.namelist()==['result.csv']
        assert z.testzip() is None
        assert z.read('result.csv')==(ROOT/'submission/result.csv').read_bytes()

def test_reference_restoration_is_separate_from_prediction():
    import assemble
    old=(ROOT/'audit/V19A_result.csv')
    # Build only the already-archived old champion input from known parent texts.
    # The direct model test above independently verifies inference.
    if not old.exists():
        # In CI this byte-level check is performed by assemble before training.
        assert (ROOT/'audit/SOURCE_ORIGINS.json').exists()
        return
    a=list(csv.DictReader(old.open()));e=list(csv.DictReader((ROOT/'audit/V18E_result.csv').open()))
    f=io.StringIO(newline='');w=csv.DictWriter(f,fieldnames=list(a[0]),lineterminator='\n');w.writeheader()
    for r,t in zip(a,e):r['pred_tap_time_len']=t['pred_tap_time_len'];w.writerow(r)
    result,z=assemble.restore_reference(f.getvalue().encode(),(ROOT/'reference_iron.json.gz.b64').read_bytes())
    assert result==(ROOT/'submission/result.csv').read_bytes()
    assert z==(ROOT/'submission/submission.zip').read_bytes()
