from pathlib import Path
import sys
import numpy as np
import pytest
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import alternative as alt
import parent_protocol as pp


def data():
    x, y, _, names, _ = pp.load_dataset()
    return x[:240], y[:240, 1], names.tolist()


@pytest.mark.parametrize("coordinates", ["original", "load_share"])
def test_fit_basis_frozen_and_model_serialization(coordinates, tmp_path):
    x, y, names = data()
    result = alt.fit_predict({"family": "orthogonal_tensor", "coordinates": coordinates}, x[:180], y[:180], x[180:], names, iterations=2)
    model = result["model"]
    np.testing.assert_allclose(model.predict(x[180:181]), model.predict(x[180:])[:1], rtol=1e-12, atol=1e-12)
    assert model.own_marginal_projection_max_abs < 1e-5
    assert all(np.isfinite(result[k]).all() for k in ("prediction", "train_prediction"))
    path = tmp_path/"model.joblib"
    joblib.dump(model, path)
    np.testing.assert_array_equal(joblib.load(path).predict(x[180:]), result["prediction"])
    values = [r["smooth_mae_penalized_objective"] for r in result["curves"]]
    assert all(b <= a+1e-6 for a,b in zip(values, values[1:]))


def test_only_declared_two_coordinate_recipes():
    with pytest.raises(ValueError):
        alt.validate_config({"family": "orthogonal_tensor", "coordinates": "original", "knots": 20})
    with pytest.raises(ValueError):
        alt.validate_config({"family": "orthogonal_tensor", "coordinates": "oracle"})


def test_raw_direct_predictions_do_not_require_any_parent():
    x, y, names = data()
    model = alt.OrthogonalTensor({"family": "orthogonal_tensor", "coordinates": "load_share"}, names)
    z, coordinates = model.coordinates(x)
    assert len(coordinates) == 9 and "upper_press_share" in coordinates
    ni = names.index("upper_press_diff")
    ti = names.index("total_press_diff")
    np.testing.assert_array_equal(z[:, 1], x[:, ni]/x[:, ti])
    result = alt.fit_predict(model.config, x[:180], y[:180], x[180:], names, iterations=0)
    assert result["selected_iterations"] == 0
    assert result["model"].transform_manifest()["parent_predictions_used_for_fit"] is False


@pytest.mark.parametrize('route',['original','local_iron','honest_time','symbolic_time','paired_time','conditional_time'])
def test_worker_writes_recomputable_evidence(tmp_path,monkeypatch,route):
    import json
    from datetime import datetime, timezone, timedelta
    import alternative_worker as worker
    import structural_alternatives
    import control_variate_models
    monkeypatch.setitem(sys.modules,'alternative',alt)
    monkeypatch.setitem(sys.modules,'structural_alternatives',structural_alternatives)
    monkeypatch.setitem(sys.modules,'control_variate_models',control_variate_models)
    x, full_y, _, names, _ = pp.load_dataset()
    x, full_y = x[:220], full_y[:220]
    (tmp_path/"data").mkdir()
    dataset = tmp_path/"data/dataset.npz"
    np.savez_compressed(dataset, X=x, y=full_y, names=names)
    (tmp_path/"SETTINGS.json").write_text(json.dumps({"stop_at": (datetime.now(timezone.utc)+timedelta(minutes=3)).isoformat()}))
    tr, va, a, b = np.arange(160), np.arange(160,220), np.arange(120), np.arange(120,160)
    base = lambda idx: np.broadcast_to(full_y[tr].mean(0), (len(idx), 2)).copy()
    parent = tmp_path/"parent.npz"
    np.savez_compressed(parent, train_idx=tr, valid_idx=va, selection_train_idx=a, selection_valid_idx=b,
                        train_oof=base(tr), valid_pred=base(va), selection_train_oof=base(a), selection_valid_pred=base(b))
    metadata = tmp_path/"parent.json"
    metadata.write_text(json.dumps({"prediction_sha256":worker.sha(parent),"parent_recipe_hash": "fixture", "contract": {"protocol_sha256": "fixture", "dataset_sha256": worker.sha(dataset)}}))
    source = Path(__file__).resolve().parents[1]
    job = {k: "test_fixture" for k in ("experiment_id", "parent_id", "family", "proposal", "hypothesis", "structural_edit", "source_hash", "claims_scope")}
    job.update(root=str(tmp_path), source_dir=str(source), source_files={n: worker.sha(source/n) for n in ("alternative.py", "alternative_worker.py")},
               dataset_hash=worker.sha(dataset), config={"family": "orthogonal_tensor", "coordinates": "load_share"}, seed=1,
               job_id="test_direct", created_at=datetime.now(timezone.utc).isoformat(), parent_recipe_hash="fixture", protocol_hash="fixture",
               observed_history_ids=[], experiment_order=0,
               folds=[{"id": "dev0", "parent_path": str(parent), "parent_hash": worker.sha(parent), "parent_metadata": str(metadata), "parent_metadata_hash": worker.sha(metadata)}])
    if route!='original':
        family={'local_iron':'local_residual','honest_time':'honest_forest','symbolic_time':'sparse_symbolic','paired_time':'paired_component','conditional_time':'conditional_component'}[route]
        job['config']={'family':family,'target_index':0 if route=='local_iron' else 1,'view':'physical'}
        files=('control_variate_models.py','paired_noise.py') if route in ('paired_time','conditional_time') else ('structural_alternatives.py',)
        job['source_files'].update({name:worker.sha(source/name) for name in files})
    path = tmp_path/"job.json"
    path.write_text(json.dumps(job))
    worker.run(path)
    row = json.loads((tmp_path/"results/test_fixture__1__dev0.json").read_text())
    with np.load(row["predictions_path"]) as result:
        inherited=1 if route=='local_iron' else 0
        np.testing.assert_array_equal(result["pred"][:,inherited], result["parent"][:,inherited])
        actual = worker.metric(result["truth"], result["pred"])
    assert actual == row["metrics"]["test_full"]
    assert Path(row["model_path"]).exists()
    assert row["selected_iterations"] in range(17)
    assert row['metrics']['metric_name']==('wmape_iron' if route=='local_iron' else 'wmape_time')
