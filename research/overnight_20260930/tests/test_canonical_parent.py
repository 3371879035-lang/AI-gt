"""Check the new parent identity and nested fitting boundary without costly training."""
from pathlib import Path
import sys, json, hashlib
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import canonical_parent as cp

def fixture_data(path, y=None):
    path.mkdir(parents=True,exist_ok=True)
    names=np.array(cp.base.load_dataset()[3])
    x=np.arange(30*len(names),dtype=float).reshape(30,-1)/100
    y=np.c_[np.arange(30)+100,np.arange(30)+50] if y is None else y
    ids=np.array(['UNIT_'+str(i) for i in range(30)])
    np.savez_compressed(path/'dataset.npz',X=x,y=y,ids=ids,names=names)
    proto={'rows':30,'feature_names':names.tolist(),'dataset_sha256':hashlib.sha256((path/'dataset.npz').read_bytes()).hexdigest(),
        'selection_fraction':.25,'selection_seed':19,'parent_oof_splits':3,'parent_oof_seed':31,
        'splits':{'dev0':{'role':'development','train':list(range(24)),'valid':list(range(24,30))}}}
    (path/'protocol.json').write_text(json.dumps(proto),encoding='utf-8')
    return y.copy()

def fake_fit(tr,va,kind,data_dir,return_metadata):
    x,y,*_=cp.base.load_dataset(data_dir)
    cp.base._check_indices(np.array(tr),np.array(va),len(x))
    p=np.repeat(y[tr].mean(0)[None,:],len(va),axis=0)
    return p,{'fit_labels_only':True}

def test_canonical_identity_rejects_legacy_substitution():
    with pytest.raises(ValueError):cp.recipe_hash(cp.LEGACY_KIND,{})
    assert cp.recipe_hash(cp.KIND,{})==cp.recipe_hash(cp.KIND,{})

def test_new_nested_parent_preserves_isolated_selection_teachers(tmp_path,monkeypatch):
    fixture_data(tmp_path)
    monkeypatch.setattr(cp,'build_parent',fake_fit)
    b=cp.get_parent_bundle('dev0',build=True,data_dir=tmp_path)
    a,bb=set(b['selection_train_idx']),set(b['selection_valid_idx'])
    outer=set(b['valid_idx'])
    assert b['metadata']['kind']==cp.KIND and b['metadata']['fit_count']==8
    for f in b['metadata']['fit_trace']:
        assert not set(f['fit_idx']) & set(f['eval_idx'])
        assert not set(f['fit_idx']) & outer
        if f['stage'].startswith('selection'):
            assert set(f['fit_idx'])<=a and not set(f['fit_idx']) & bb

def test_outer_labels_do_not_change_any_parent_prediction(tmp_path,monkeypatch):
    y=fixture_data(tmp_path/'a')
    monkeypatch.setattr(cp,'build_parent',fake_fit)
    a=cp.get_parent_bundle('dev0',build=True,data_dir=tmp_path/'a')
    y[24:]+=10000
    fixture_data(tmp_path/'b',y)
    b=cp.get_parent_bundle('dev0',build=True,data_dir=tmp_path/'b')
    for name in ('selection_train_oof','selection_valid_pred','train_oof','valid_pred'):
        np.testing.assert_array_equal(a[name],b[name])

def test_selection_b_labels_do_not_enter_selection_a_oof(tmp_path,monkeypatch):
    y=fixture_data(tmp_path/'a')
    monkeypatch.setattr(cp,'build_parent',fake_fit)
    a=cp.get_parent_bundle('dev0',build=True,data_dir=tmp_path/'a')
    y[a['selection_valid_idx']]+=10000
    fixture_data(tmp_path/'b',y)
    b=cp.get_parent_bundle('dev0',build=True,data_dir=tmp_path/'b')
    for name in ('selection_train_oof','selection_valid_pred'):
        np.testing.assert_array_equal(a[name],b[name])

def test_confirmation_requires_frozen_finalist_permission():
    with pytest.raises(PermissionError):
        cp.get_parent_bundle('confirmation',data_dir=cp.base.DATA)

def test_overlap_is_rejected_before_training():
    with pytest.raises(ValueError,match='overlap'):
        cp.build_parent(np.arange(6),np.array([5,6]),data_dir=cp.base.DATA)
