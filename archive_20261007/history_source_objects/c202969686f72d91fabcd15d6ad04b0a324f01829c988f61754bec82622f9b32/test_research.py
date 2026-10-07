import importlib.util
from pathlib import Path
import numpy as np
import pytest

SPEC=importlib.util.spec_from_file_location('structural_research_test',Path(__file__).parents[1]/'research.py')
r=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(r)


def test_time_replaces_expert_not_half_of_existing_champion_again():
    champion=np.array([[100.,12.],[110.,13.]])
    mdv2=np.array([[100.,10.],[110.,10.]])
    expert=np.array([[999.,20.],[999.,30.]])
    out=r.deploy(expert,champion,mdv2,'time')
    np.testing.assert_array_equal(out,[[100.,15.],[110.,20.]])
    np.testing.assert_array_equal(champion,[[100.,12.],[110.,13.]])


def test_iron_preserves_current_champion_time():
    out=r.deploy([[102.,99.]],[[100.,12.]],[[100.,10.]],'iron')
    np.testing.assert_array_equal(out,[[102.,12.]])


def test_invalid_scope_and_predictions_refuse():
    with pytest.raises(ValueError):r.deploy([[1.,1.]],[[1.,1.]],[[1.,1.]],'both')
    with pytest.raises(ValueError):r.deploy([[-1.,1.]],[[1.,1.]],[[1.,1.]],'iron')


def test_changed_hash_is_rejected(tmp_path,monkeypatch):
    monkeypatch.setattr(r,'REPO',tmp_path)
    path=tmp_path/'source.py'
    path.write_text('original')
    hashes={'source.py':r.sha(path)}
    r.verify_hashes(hashes)
    path.write_text('changed')
    with pytest.raises(ValueError):r.verify_hashes(hashes)


def test_negative_improvement_remains_negative():
    truth=np.array([[100.,10.],[100.,10.]])
    base=r.metric(truth,truth)
    candidate=r.metric(truth,truth*1.1)
    assert candidate['score']-base['score']==pytest.approx(-10.)


def test_altered_recipe_or_seed_refused_even_with_same_identity():
    job=dict(id='a',recipe={'x':1},seed=10)
    batch={'jobs':[job]}
    r.require_frozen_job(job,batch)
    with pytest.raises(ValueError):r.require_frozen_job(dict(job,seed=11),batch)
    with pytest.raises(ValueError):r.require_frozen_job(dict(job,recipe={'x':2}),batch)


def test_reference_integrity_is_checked_as_strictly_as_candidates(tmp_path):
    path=tmp_path/'pred.npz'
    np.savez(path,train=[1,2],valid=[3],raw=[[100.,10.]])
    job={'id':'reference','seed':260929}
    protocol={'evidence_group':'x','fold':{'train':[1,2],'valid':[3]}}
    result={'id':'reference','status':'completed','proposal':job,'evidence_group':'x','prediction_sha256':r.sha(path)}
    np.testing.assert_array_equal(r.verify_result(job,result,protocol,path),[[100.,10.]])
    wrong=dict(result,proposal=dict(job,seed=260930))
    with pytest.raises(ValueError):r.verify_result(job,wrong,protocol,path)
    np.savez(path,train=[1,3],valid=[2],raw=[[100.,10.]])
    with pytest.raises(ValueError):r.verify_result(job,result,protocol,path)
    result['prediction_sha256']=r.sha(path)
    with pytest.raises(ValueError):r.verify_result(job,result,protocol,path)
