import importlib
import numpy as np
import pytest


def calibration_module():
    try:
        return importlib.import_module('teacher_calibration')
    except ModuleNotFoundError:
        pytest.fail('teacher_calibration implementation is missing')


def data():
    rng=np.random.default_rng(33)
    x=rng.normal(size=(80,4))
    base=np.c_[500+15*x[:,0],120+4*x[:,1]]
    y=base+np.array([3.,-2.])
    return x,base,y


def test_identity_is_exact_without_fitting_labels():
    m=calibration_module();x,b,y=data()
    c=m.TeacherCorrection('identity').fit(x,b,y)
    np.testing.assert_array_equal(c.predict(x,b),b)
    assert c.metadata()['correction_parameters']==0


def test_bias_lad_learns_offset_instead_of_changing_a_name():
    m=calibration_module();x,b,y=data()
    c=m.TeacherCorrection('bias_lad').fit(x,b,y)
    np.testing.assert_allclose(c.predict(x,b),y,atol=1e-8)
    assert c.metadata()['correction_parameters']==2


def test_log_bias_uses_multiplicative_not_additive_residual():
    m=calibration_module();x,b,y=data();y=b*np.array([1.05,.95])
    c=m.TeacherCorrection('bias_lad',coordinate='log').fit(x,b,y)
    np.testing.assert_allclose(c.predict(x,b),y,atol=1e-8)


def test_affine_lad_learns_cross_target_linear_structure():
    m=calibration_module();x,b,y=data();y=b.copy()
    y[:,0] += .2*(b[:,1]-120)+2
    y[:,1] += -.03*(b[:,0]-500)-1
    c=m.TeacherCorrection('affine_lad',penalty=0).fit(x,b,y)
    np.testing.assert_allclose(c.predict(x,b),y,atol=1e-6)
    assert c.metadata()['correction_parameters']==6


def test_partial_scope_leaves_other_target_exactly_untouched():
    m=calibration_module();x,b,y=data()
    c=m.TeacherCorrection('bias_lad',target_scope='time').fit(x,b,y)
    p=c.predict(x,b)
    np.testing.assert_array_equal(p[:,0],b[:,0])
    np.testing.assert_allclose(p[:,1],y[:,1],atol=1e-8)


def test_training_stats_do_not_depend_on_query_rows_or_batch_size():
    m=calibration_module();x,b,y=data()
    c=m.TeacherCorrection('context_ridge',penalty=2).fit(x,b,y)
    before=c.metadata()['feature_mean'].copy()
    p=c.predict(x,b)
    batch=np.vstack([c.predict(x[i:i+1],b[i:i+1]) for i in range(len(x))])
    np.testing.assert_allclose(p,batch,atol=1e-8)
    c.predict(x*10,b*2)
    assert c.metadata()['feature_mean']==before


def test_zero_training_residual_does_not_invent_correction():
    m=calibration_module();x,b,_=data()
    for mode in ['affine_lad','context_ridge','context_lad']:
        c=m.TeacherCorrection(mode,penalty=1).fit(x,b,b)
        np.testing.assert_allclose(c.predict(x,b),b,atol=1e-8)


@pytest.mark.parametrize('bad', [np.nan, np.inf, -1., 0.])
def test_invalid_teacher_predictions_are_rejected(bad):
    m=calibration_module();x,b,y=data();b[0,0]=bad
    with pytest.raises(ValueError):m.TeacherCorrection('bias_lad').fit(x,b,y)


def test_oof_builder_excludes_every_heldout_row_and_never_consumes_eval_labels():
    m=calibration_module();x,b,y=data();ids=np.arange(1000,1080)
    traces=[]
    def predictor(tx,ty,qx):
        from sklearn.linear_model import Ridge
        return Ridge(alpha=.1).fit(tx,ty).predict(qx)
    oof,q,trace=m.build_teacher_oof(x,y,x[:7],ids,seed=17,predictor=predictor)
    assert oof.shape==y.shape and q.shape==(7,2)
    val=[]
    for t in trace[:-1]:
        assert not (set(t['train_ids'])&set(t['valid_ids']))
        val+=t['valid_ids']
    assert sorted(val)==ids.tolist()
    assert trace[-1]['train_ids']==ids.tolist()


def test_unsupported_modes_fail_explicitly():
    m=calibration_module()
    with pytest.raises(ValueError):m.TeacherCorrection('pretend_method')


def test_fitted_historical_teacher_agrees_with_existing_frozen_components():
    m=calibration_module()
    assert hasattr(m,'HistoricalComponentTeacher'), 'Missing serializable historical teacher'
    from learners import _history_components, _teacher_v16
    from pathlib import Path
    _,names,_=_history_components()
    from core import read_train
    d=read_train(Path(__file__).resolve().parents[2]/'v20y_final_20260926'/'data').iloc[:70]
    x=d[names].to_numpy();y=d[['tap_iron','tap_time_len']].to_numpy()
    model=m.HistoricalComponentTeacher(names).fit(x[:55],y[:55])
    np.testing.assert_allclose(model.predict(x[55:]),_teacher_v16(x[:55],y[:55],x[55:],names),rtol=0,atol=1e-8)


def test_experiment_protocol_relocates_only_paths_not_folds():
    try:ex=importlib.import_module('calibration_experiment')
    except ModuleNotFoundError:pytest.fail('calibration_experiment implementation missing')
    tasks=ex.recovered_tasks()
    import json
    from pathlib import Path
    old=json.loads((Path(ex.HERE)/'runs/cpu_v2_01/PROTOCOL.json').read_text())
    for t,o in zip(tasks,old['fold_tasks']):
        assert t['train']==o['train'] and t['valid']==o['valid']
        assert Path(t['path']).is_file()
        assert not set(t['train'])&set(t['valid'])
