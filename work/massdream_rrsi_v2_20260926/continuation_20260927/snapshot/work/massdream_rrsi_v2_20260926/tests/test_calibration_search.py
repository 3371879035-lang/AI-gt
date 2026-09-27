import importlib
import pytest


def engine():
    try:return importlib.import_module('engine_calibration')
    except ModuleNotFoundError:pytest.fail('calibration-aware engine is missing')


def recipe(**kw):
    r=dict(family='teacher_calibration',target='raw',representation='standard',depth=0,width=64,epochs=120,
           ridge=1.,mix=1.,target_scope='both',teacher_kind='v16_components',calibration_mode='affine_lad',calibration_penalty=.0001)
    r.update(kw);return r


def test_calibration_parameters_change_effective_recipe_not_just_metadata():
    e=engine()
    assert e.fingerprint(recipe())!=e.fingerprint(recipe(calibration_mode='context_ridge'))
    assert e.fingerprint(recipe())!=e.fingerprint(recipe(calibration_penalty=.001))
    assert e.fingerprint(recipe())==e.fingerprint(recipe(width=128,depth=2,epochs=360,ridge=10.))


def test_noop_full_champion_teacher_is_not_a_new_candidate():
    e=engine()
    p={'recipe':recipe(teacher_kind='v20y_full',calibration_mode='identity')}
    assert not e.screen_program(p)['accepted']


def test_calibration_founder_is_not_forced_back_into_residual_mlp():
    e=engine()
    r=recipe();p=dict(id='cal',island='history_teacher',recipe=r,rationale='fixed teacher/correction failure contrast')
    pop=e.generate_population([],n=4096,seed=23,proposals=[p])
    assert len(pop)==4096 and len({x['fingerprint'] for x in pop})==4096
    assert any(x.get('faithful_agent_founder') and x['fingerprint']==e.fingerprint(r) for x in pop)
    assert any(x['recipe']['family']=='teacher_calibration' for x in pop)


def test_calibration_generation_does_not_mutate_legacy_engine():
    e=engine();import engine as old
    assert 'teacher_calibration' not in old.FAMILIES
    assert 'teacher_calibration' in e.FAMILIES
