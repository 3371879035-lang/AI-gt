import importlib
import pytest


def module():
    try:return importlib.import_module('resume_search_driver')
    except ModuleNotFoundError:pytest.fail('resume_search_driver missing')


def test_compiler_preserves_real_calibration_and_target_mapping():
    m=module()
    r=dict(family='teacher_calibration',teacher_kind='v20y_full',calibration_mode='affine_lad',calibration_penalty=.001,
           target='log',target_scope='iron',mix=.5,depth=2,width=128,epochs=360,ridge=10,representation='pressure')
    spec=m.calibration_spec(r,'new')
    assert spec['mode']=='affine_lad' and spec['coordinate']=='log' and spec['penalty']==.001
    assert spec['target_scope']=='iron' and spec['mix']==.5 and spec['teacher_kind']=='v20y_full'


def test_controller_budget_counts_executed_recipe_not_dream_programs():
    m=module()
    chosen={'massdream':['x','y'],'fixed':['x','z'],'round_robin':['v','w']}
    c=m.budget_accounting(chosen)
    assert c['per_controller']=={'massdream':2,'fixed':2,'round_robin':2}
    assert c['unique_real_jobs']==5
    assert c['candidate_fold_evaluations']==15


def test_timeout_is_not_converted_to_zero_gain():
    m=module()
    assert m.usable_result({'status':'timeout','outcome':{'delta_score':0}}) is False
    assert m.usable_result({'status':'completed','outcome':{'delta_score':-.2,'delta_iron':-.1,'delta_time':-.1}})
