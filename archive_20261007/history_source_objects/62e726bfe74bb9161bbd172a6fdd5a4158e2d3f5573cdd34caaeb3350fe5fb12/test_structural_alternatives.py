from pathlib import Path
import sys
import joblib
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import structural_alternatives as alt


def dataset():
    rng=np.random.default_rng(766)
    x=rng.normal(size=(180,len(alt.PHYSICAL)))+10.
    x[:,-1]=rng.integers(1,3,len(x))
    p=np.column_stack([400.+x[:,0],100.+x[:,1]])
    y=p.copy();y[:,0]+=2*(x[:,3]-10);y[:,1]+=.5*(x[:,4]-10)
    return x,y,p,alt.PHYSICAL


@pytest.mark.parametrize('family',['local_residual','honest_forest','sparse_symbolic'])
def test_deploy_reload_no_query_labels_and_non_target_inherited(family,tmp_path):
    x,y,p,names=dataset();cfg={'family':family,'target_index':1,'view':'physical'}
    settings={'steps':3} if family=='sparse_symbolic' else {'enabled':True}
    fit=alt.fit_predict(cfg,x[:120],y[:120],p[:120],x[120:],p[120:],names,718,selected_settings=settings)
    assert np.array_equal(fit['prediction'][:,0],p[120:,0])
    assert all('selection_wmape' not in row for row in fit['curves'])
    path=tmp_path/'model.joblib';joblib.dump(fit['model'],path)
    assert np.array_equal(fit['prediction'],joblib.load(path).predict(x[120:],p[120:]))
    q=np.row_stack([x[120:],np.full((1,x.shape[1]),11.)])
    qp=np.row_stack([p[120:],[[410.,110.]]])
    np.testing.assert_allclose(fit['prediction'],fit['model'].predict(q,qp)[:-1],rtol=1e-12,atol=1e-12)


def test_honest_tree_structure_and_estimation_labels_are_disjoint():
    x,y,p,names=dataset();cfg={'family':'honest_forest','target_index':1,'view':'physical'}
    first=alt.HonestForest(cfg,names,718).fit(x,y,p,lambda:None)
    for split in first.partition_audit:
        assert not np.intersect1d(split['structure_indices'],split['estimate_indices']).size
        assert len(np.union1d(split['structure_indices'],split['estimate_indices']))==len(x)
    changed=y.copy();changed[first.partition_audit[0]['estimate_indices'],1]+=10
    second=alt.HonestForest(cfg,names,718).fit(x,changed,p,lambda:None)
    assert np.array_equal(first.trees[0][0].tree_.threshold,second.trees[0][0].tree_.threshold)
    assert first.trees[0][1]!=second.trees[0][1]


def test_iron_only_residual_preserves_time_and_disabled_is_exact_parent():
    x,y,p,names=dataset();cfg={'family':'local_residual','target_index':0,'view':'context'}
    fit=alt.fit_predict(cfg,x[:120],y[:120],p[:120],x[120:],p[120:],names,718,selected_settings={'enabled':True})
    assert np.array_equal(fit['prediction'][:,1],p[120:,1])
    fit['model'].enabled=False
    assert np.array_equal(fit['model'].predict(x[120:],p[120:]),p[120:])


def test_symbolic_outer_refit_is_unaffected_by_selection_labels():
    x,y,p,names=dataset();cfg={'family':'sparse_symbolic','target_index':1}
    args=(cfg,x[:120],y[:120],p[:120],x[120:],p[120:],names,718)
    one=alt.fit_predict(*args,selected_settings={'steps':3},selection_y=y[120:])
    two=alt.fit_predict(*args,selected_settings={'steps':3},selection_y=y[120:]*100)
    assert np.array_equal(one['prediction'],two['prediction'])
    assert one['model'].selected==two['model'].selected
