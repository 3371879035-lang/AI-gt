"""Joint residual tests use synthetic authenticated packs and no model fits."""
import importlib.util
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

HERE=Path(__file__).resolve().parent

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

@pytest.fixture
def m():
    assert (HERE/'joint_residual.py').is_file(), 'joint residual implementation missing'
    return load('joint_tested',HERE/'joint_residual.py')

def fixture(m,tmp_path,monkeypatch):
    p=load('pipeline_joint_tests',HERE/'pipeline_oof.py')
    rng=np.random.default_rng(72);x=rng.normal(size=(36,3));x[:,2]=(x[:,2]>0)
    y=np.column_stack([100+4*x[:,0],50+3*x[:,1]])
    names=['a','b','binary'];ids=np.array([f'id{i}' for i in range(len(x))])
    frame=pd.DataFrame(x,columns=names);frame.insert(0,'sample_id',ids)
    frame[p.TARGETS]=y
    root=p.home(tmp_path);root.mkdir(parents=True)
    jobs=p.make_jobs({'dev0':list(range(len(x)))})
    proto=dict(folds={'dev0':list(range(len(x)))},jobs=jobs,identities={'dev0':p.identity(frame,names)},
       recipes={},source_and_input_sha256={},train_only=True,evaluation_inputs=False)
    ph='frozen_protocol';raw={k:np.tile([100.,50.],(len(x),1)) for k in p.RAW_COMPONENTS}
    arrays=p.compose(raw,len(x));arrays.update(outer_rows=np.arange(len(x)),sample_ids=ids,subfold=np.full(len(x),-1,dtype=int))
    receipts=[]
    for job in jobs:
        q=job['query_idx'];sub=int(job['id'].rsplit('_',1)[1]);arrays['subfold'][q]=sub
        values={k:arrays[k][q] for k in p.COMPONENTS}
        values.update(query_idx=np.array(q),outer_rows=np.array(q),sample_ids=ids[q],subfold=np.full(len(q),sub,dtype=int))
        out=root/'jobs'/job['id'];out.mkdir(parents=True)
        p.save_arrays(out/'prediction.npz',values)
        record=dict(status='completed',protocol_sha256=ph,job=dict(job,protocol_sha256=ph),
            source_pre_sha256={},source_post_sha256={},prediction_sha256=p.sha(out/'prediction.npz'),
            array_sha256={k:p.ahash(v) for k,v in values.items()},fit_identity=p.identity(frame.iloc[job['fit_idx']],names),
            query_rows_sha256=p.digest(ids[q].tolist()),query_x_sha256=p.ahash(x[q]))
        p.write(out/'result.json',record)
        receipts.append(dict(id=job['id'],result_sha256=p.sha(out/'result.json'),prediction_sha256=record['prediction_sha256']))
    comparison=dict(passed=True)
    p.write(root/'MDV2_COMPARISON.json',comparison)
    base=root/'packs'/'dev0';base.parent.mkdir()
    p.save_arrays(base.with_suffix('.npz'),arrays)
    metadata=dict(fold='dev0',train_only=True,protocol_sha256=ph,identity=proto['identities']['dev0'],
        prediction_sha256=p.sha(base.with_suffix('.npz')),array_sha256={k:p.ahash(v) for k,v in arrays.items()},
        jobs=receipts,comparison_sha256=p.sha(root/'MDV2_COMPARISON.json'),mdv2_time_comparison={'passed':True})
    p.write(base.with_suffix('.json'),metadata)
    p.write(root/'ASSEMBLED.json',dict(protocol_sha256=ph,packs={'dev0':p.sha(base.with_suffix('.json'))},comparison_sha256=metadata['comparison_sha256']))
    monkeypatch.setattr(p,'checked_protocol',lambda *args:(proto,ph))
    def forbidden(*args,**kwargs):raise AssertionError('Outer dataset loader called')
    monkeypatch.setattr(p,'read_data',forbidden);monkeypatch.setattr(p,'load_pack',forbidden)
    def components(repo,fit,query,names,recipes):
        assert not set(p.TARGETS)&set(query.columns)
        assert np.array_equal(fit[names].to_numpy(),x)
        assert np.array_equal(fit[p.TARGETS].to_numpy(),y)
        z=query[names].to_numpy()
        return {k:np.column_stack([100+z[:,0],50+z[:,1]]) for k in p.RAW_COMPONENTS}
    monkeypatch.setattr(p,'deployed_components',components)
    monkeypatch.setattr(m,'_pipeline',lambda:p)
    return p,x,y,names,root


def test_rank_one_couples_targets_and_rank_two_matches_ridge(m):
    rng=np.random.default_rng(19);x=rng.normal(size=(80,8));y=rng.normal(size=(80,2));y[:,0]+=x[:,0];y[:,1]+=2*x[:,1]
    one=m.fit_correction(x,y,1);full=m.fit_correction(x,y,2)
    assert np.linalg.matrix_rank(one['coef'],tol=1e-10)<=1
    ref=Ridge(alpha=100.).fit(x,y)
    np.testing.assert_allclose(np.c_[np.ones(len(x)),x]@full['coef'],ref.predict(x),atol=1e-12)
    changed=y.copy();changed[:,1]*=4
    assert not np.allclose(one['coef'][:,0],m.fit_correction(x,changed,1)['coef'][:,0])


def test_query_batch_cannot_change_basis_or_predictions(m,tmp_path,monkeypatch):
    p,x,y,names,_=fixture(m,tmp_path,monkeypatch)
    recipe=dict(fold='dev0',rank=1,repo=str(tmp_path))
    q=x[:3]+.15
    one,meta=m.fit_predict(recipe,x,y,q,260927,names)
    two,_=m.fit_predict(recipe,x,y,np.r_[q,np.full((10,3),1000.)],260927,names)
    np.testing.assert_allclose(one,two[:3],atol=1e-10)
    assert meta['train_predictions'].shape==y.shape
    assert meta['base_eval_predictions'].shape==one.shape
    assert meta['actual_fit_count']==5
    assert np.asarray(meta['coefficients']).shape[1]==2
    assert meta['basis']['linear_features']==names
    assert meta['basis']['spline_features']==['a','b']


def test_exact_pack_identity_refuses_changed_labels_or_order(m,tmp_path,monkeypatch):
    _,x,y,names,_=fixture(m,tmp_path,monkeypatch)
    for xx,yy in [(x,y+1),(x[::-1],y[::-1])]:
        with pytest.raises(ValueError,match='identity'):
            m.fit_predict(dict(fold='dev0',rank=1,repo=str(tmp_path)),xx,yy,x[:1],1,names)


def test_corrupt_job_receipt_refused_without_loading_outer_labels(m,tmp_path,monkeypatch):
    _,x,y,names,root=fixture(m,tmp_path,monkeypatch)
    path=next((root/'jobs').glob('*/result.json'))
    path.write_text(path.read_text()+' ',encoding='utf8')
    with pytest.raises(ValueError,match='receipt'):
        m.fit_predict(dict(fold='dev0',rank=2,repo=str(tmp_path)),x,y,x[:1],1,names)


def test_no_unapproved_hyperparameter_override(m):
    with pytest.raises(ValueError,match='rank'):
        m.fit_correction(np.ones((5,2)),np.ones((5,2)),3)
