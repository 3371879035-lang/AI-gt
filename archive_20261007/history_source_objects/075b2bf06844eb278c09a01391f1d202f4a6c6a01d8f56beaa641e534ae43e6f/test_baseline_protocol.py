from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import baseline_protocol as bp


def test_readonly_canonical_t2_cache_is_same_seven_network_recipe():
    x,y,ids,names,protocol=bp.load_dataset()
    assert x.shape==(2754,22) and y.shape==(2754,2)
    recipes=[]
    for fold in ("dev0","dev1","dev2"):
        b=bp.get_parent_bundle(fold,kind="t2")
        recipes.append(b["metadata"]["parent_recipe_hash"])
        assert b["metadata"]["kind"]==bp.T2_KIND
        assert b["metadata"]["fit_count"]==8
        assert b["historically_reused"]
        assert Path(b["prediction_path"]).exists()
    assert len(set(recipes))==1


def test_recipe_preserves_19_unique_members_and_7_plus16_roles():
    r=bp.w07_recipe()
    assert len(r["members"])==19 and len(r["jobs"])==13
    assert len(r["roles"]["base6"])==7 and len(r["roles"]["top16"])==16
    assert r["full_training_calibration_reused"] is False
    assert "training_only_calibration_minutes" not in r
    assert "calibration_source_sha256" not in r


def fake_protocol():
    return {"rows":36,"selection_fraction":.25,"selection_seed":19,"parent_oof_splits":3,"parent_oof_seed":31}


def test_outer_and_selection_b_labels_cannot_enter_parent_teacher():
    protocol=fake_protocol();tr=np.arange(24);va=np.arange(24,36)
    y=np.c_[np.arange(36)+100,np.arange(36)+50].astype(float)
    def run(values):
        def predict(a,b):
            assert not set(a)&set(b)
            return np.broadcast_to(values[a].mean(0),(len(b),2)).copy(),{"fit":a.tolist()}
        return bp.nested_bundle(tr,va,protocol,predict)
    a,trace=run(y)
    changed=y.copy();changed[va]+=10000
    b,_=run(changed)
    for k in ("train_oof","valid_pred","selection_train_oof","selection_valid_pred"):
        np.testing.assert_array_equal(a[k],b[k])
    changed=y.copy();changed[a["selection_valid_idx"]]+=10000
    b,_=run(changed)
    for k in ("selection_train_oof","selection_valid_pred"):
        np.testing.assert_array_equal(a[k],b[k])
    for f in trace:
        assert not set(f["fit_idx"]) & set(va)


def test_calibration_is_fit_only_and_never_uses_global_shift(tmp_path,monkeypatch):
    p=fake_protocol();x=np.zeros((36,22));y=np.c_[np.arange(36)+100,np.arange(36)+50].astype(float)
    monkeypatch.setattr(bp,"CACHE",tmp_path)
    monkeypatch.setattr(bp,"load_dataset",lambda:(x,y,np.arange(36),np.arange(22),dict(p,dataset_sha256="fixture")))
    monkeypatch.setattr(bp,"recipe_hash",lambda k:"fixture_recipe")
    calls=[]
    def raw(a,b,build=False):
        calls.append((a.copy(),b.copy()))
        parent=np.broadcast_to(y[a].mean(0),(len(b),2)).copy()
        candidate=parent.copy();candidate[:,1]+=float(y[a,1].mean())/100
        return candidate,parent,{"fit_idx":a.tolist()}
    monkeypatch.setattr(bp,"raw_w07_predict",raw)
    pred,meta=bp.calibrated_w07_predict(np.arange(24),np.arange(24,36),build=True)
    assert len(calls)==4
    assert meta["calibration_fit_idx"]==list(range(24))
    assert meta["full_data_calibration_used"] is False
    for a,b in calls:
        assert not set(a)&set(b)
        assert max(a)<24
    # Balanced three-fold means make this fixture's local shift exact.
    assert meta["calibration_shift_minutes"]==pytest.approx(y[:24,1].mean()/100)


def test_confirmation_gate_and_fit_overlap():
    with pytest.raises(PermissionError):bp.get_parent_bundle("confirmation")
    with pytest.raises(ValueError,match="overlap"):bp.check_indices(np.arange(10),np.array([9,10]),2754)
