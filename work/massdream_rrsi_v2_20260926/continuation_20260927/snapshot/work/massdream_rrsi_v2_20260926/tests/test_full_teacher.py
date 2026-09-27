import importlib
import numpy as np
import pytest


def mod():
    try:return importlib.import_module('full_teacher_round')
    except ModuleNotFoundError:pytest.fail('full_teacher_round missing')


def test_full_teacher_matches_frozen_pipeline_on_real_features():
    m=mod()
    d=m.read_train(m.CHAMPION/'data').iloc[:100]
    x=d[m.ALL_FEATURES].to_numpy();y=d[m.TARGETS].to_numpy()
    model=m.FullTeacher().fit(x[:80],y[:80])
    reference=m.V20Y().fit(d.iloc[:80])
    np.testing.assert_allclose(model.predict(x[80:]),reference.predict(d.iloc[80:].drop(columns=m.TARGETS)),atol=1e-8,rtol=0)


def test_full_teacher_rejects_wrong_feature_width():
    m=mod()
    with pytest.raises(ValueError):m.FullTeacher().fit(np.ones((10,2)),np.ones((10,2)))


def test_correction_does_not_call_frozen_teacher_by_sample_id():
    # Single shared teacher function uses features only; no sample IDs at prediction API.
    m=mod();import inspect
    assert list(inspect.signature(m.FullTeacher.predict).parameters)==['self','x']
