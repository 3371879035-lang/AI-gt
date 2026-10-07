"""Regression: preserve historical evaluation batch, then fit train diagnostics."""
import copy
import importlib.util
from pathlib import Path
import numpy as np
import pytest

HERE=Path(__file__).resolve().parent

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

helpers=load('joint_v2_test_helpers',HERE/'test_joint_residual.py')

@pytest.fixture
def m():
    path=HERE/'joint_residual_v2.py'
    # Before the repair, execute the frozen implementation to expose the batch bug.
    return load('joint_v2_tested',path if path.exists() else HERE/'joint_residual.py')


def test_evaluation_batch_first_training_batch_second_and_fixed_fit_identity(m,tmp_path,monkeypatch):
    p,x,y,names,_=helpers.fixture(m,tmp_path,monkeypatch)
    original=p.deployed_components;calls=[];q=x[:3]+.15
    def component_calls(repo,fit,query,features,recipes):
        calls.append((fit.copy(),query.copy(),copy.deepcopy(recipes),list(features)))
        return original(repo,fit,query,features,recipes)
    monkeypatch.setattr(p,'deployed_components',component_calls)
    pred,meta=m.fit_predict(dict(fold='dev0',rank=1,repo=str(tmp_path)),x,y,q,260927,names)
    assert len(calls)==2, 'Need separate fresh evaluation and train pipeline fits'
    np.testing.assert_array_equal(calls[0][1].to_numpy(),q)
    np.testing.assert_array_equal(calls[1][1].to_numpy(),x)
    assert calls[0][0].equals(calls[1][0])
    assert calls[0][2]==calls[1][2]
    assert calls[0][3]==calls[1][3]==names
    assert list(calls[0][1].columns)==list(calls[1][1].columns)==names
    assert meta['actual_fit_count']==9
    assert meta['actual_fit_count_is_lower_bound'] is True
    assert pred.shape==(len(q),2)
    assert meta['train_predictions'].shape==y.shape


@pytest.mark.parametrize('rank',[1,2])
def test_scientific_coefficients_identical_to_frozen_v1(m,tmp_path,monkeypatch,rank):
    p,x,y,names,_=helpers.fixture(m,tmp_path,monkeypatch)
    frozen=load('joint_v1_compare',HERE/'joint_residual.py')
    monkeypatch.setattr(frozen,'_pipeline',lambda:p)
    recipe=dict(fold='dev0',rank=rank,repo=str(tmp_path));q=x[:5]+.13
    before,old=frozen.fit_predict(recipe,x,y,q,260927,names)
    after,new=m.fit_predict(recipe,x,y,q,260927,names)
    np.testing.assert_array_equal(new['coefficients'],old['coefficients'])
    np.testing.assert_array_equal(new['output_projection'],old['output_projection'])
    assert new['basis']==old['basis']
    np.testing.assert_array_equal(before,after)
    np.testing.assert_array_equal(new['train_predictions'],old['train_predictions'])
