"""Tiny synthetic-only mathematical and source-equality checks, on CPU.

This creates a prepared synthetic warm checkpoint without calling any fitting
function. Actual official row files, cached teacher predictions and metric truth
are never loaded. It does not emit a head READY or source-freeze artifact.
"""
from __future__ import annotations

import ast
import copy
import importlib.util
import inspect
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

import composed_risk_head as head


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DIST_SOURCE = ROOT / "matched_control" / "snapshot" / "distribution.py"
ACTUAL_SOURCE = ROOT / "matched_control" / "snapshot" / "warm_channel_coupling_original.py"


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def prepared_synthetic_warm(folder):
    spec = importlib.util.spec_from_file_location("_synthetic_prepared_distribution", DIST_SOURCE)
    dist = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dist)
    names = ["synthetic_a", "synthetic_b", "synthetic_c"]
    rng = np.random.default_rng(93003)
    x = rng.normal(size=(12, 3)).astype(np.float64)
    qx = rng.normal(size=(5, 3)).astype(np.float64)
    y = np.column_stack((np.linspace(70., 81., len(x)), np.linspace(8., 19., len(x))))
    qy = np.column_stack((np.linspace(80., 84., len(qx)), np.linspace(10., 14., len(qx))))
    recipe = dist.validate_recipe({"backbone": "additive", "input_features": names,
                                   "pair_names": [[names[0], names[1]]],
                                   "mode": "median_mae", "target_scope": "time",
                                   "width": 4, "depth": 2})
    model = dist._model(len(names), y, [1], recipe, head.WARM_SEED)
    # Prepared deterministic synthetic tensors, never optimized or fit.
    with torch.no_grad():
        model.median_head.weight.copy_(torch.linspace(-.2, .3, model.median_head.weight.numel()).reshape_as(model.median_head.weight))
        model.median_head.bias.fill_(.02)
    checkpoint = {"recipe": recipe, "seed": head.WARM_SEED, "cols": [1],
                  "center": x.mean(0).tolist(), "scale": x.std(0).tolist(),
                  "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
    path = folder / "synthetic_warm.pt"
    torch.save(checkpoint, path)
    cfg = {"coupling": "bilinear", "readout": "direct", "max_epochs": 120,
           "member_coefficient": head.MEMBER_COEFFICIENT,
           "warm_checkpoint_path": str(path), "warm_checkpoint_sha256": head.file_sha256(path),
           "warm_source_path": str(DIST_SOURCE), "warm_source_sha256": head.file_sha256(DIST_SOURCE)}
    parent = np.column_stack((y[:, 0] + .3, y[:, 1] + np.linspace(-.4, .5, len(y))))
    qparent = np.column_stack((qy[:, 0] + .2, qy[:, 1] + .7))
    return cfg, x, y, parent, qx, qy, qparent, names


def parent_packet(folder, x, parent):
    ids = np.asarray([f"synthetic-fit-{i}" for i in range(len(x))])
    idx = np.arange(len(x), dtype=np.int64)
    packet = folder / "synthetic_oof_parent.npz"
    np.savez_compressed(packet, fit_ids=ids, fit_idx=idx, parent=parent)
    sources = {"synthetic_not_actual_teacher_source": "0" * 64}
    ready_path = folder / "synthetic_cache_READY.json"
    ready_path.write_text(json.dumps({"status": "READY", "sources": sources,
                                      "required_job_count": 378, "completed_job_count": 378,
                                      "all_required_jobs_complete": True,
                                      "blind_artifact_gate_passed": True,
                                      "synthetic_only": True}), encoding="utf-8")
    meta_path = folder / "synthetic_OOF_PARENT.json"
    meta = {"schema": "strict_calibrated_W07_OOF_v1", "complete_calibrated_oof": True,
            "fold": "synthetic", "fit_rows": len(x),
            "fit_ids_sha256": head.ids_sha256(ids), "fit_indices_sha256": head.array_sha256(idx),
            "fit_x_sha256": head.array_sha256(x), "parent_array_sha256": head.array_sha256(parent),
            "parent_path": str(packet), "parent_sha256": head.file_sha256(packet),
            "ready_path": str(ready_path), "ready_sha256": head.file_sha256(ready_path),
            "sources": sources, "calibration_teacher_excludes_heldout_rows": True,
            "row_coverage_once": True,
            "raw_roles": [{"role": "synthetic_raw_row_excluded"}],
            "nested_roles": [{"role": "synthetic_nested_calibration_row_excluded"}]}
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    binding = {"metadata_path": str(meta_path), "metadata_sha256": head.file_sha256(meta_path),
               "fit_ids": ids, "fit_idx": idx, "expected_sources": sources}
    return binding, meta_path, meta


def check_initialization(cfg, x, y, names):
    a = head._original.WarmChannelCoupling(cfg, names, head.COUPLING_SEED)
    b = head.ComposedRiskHead(cfg, names, head.COUPLING_SEED)
    ast, alog = a.initialize(x, y)
    bst, blog = b.initialize(x, y)
    require(torch.equal(ast, bst) and torch.equal(alog, blog), "Original warm/reference tensors differ")
    require(a.columns == b.columns and a.loss_scale == b.loss_scale and a.lower == b.lower and a.upper == b.upper,
            "Original preprocessing/target units differ")
    for key, value in a.original.state_dict().items():
        require(torch.equal(value, b.original.state_dict()[key]), "Warm tensor initialization differs: " + key)
    for key, value in a.coupling.state_dict().items():
        require(torch.equal(value, b.coupling.state_dict()[key]), "Coupling initialization differs: " + key)
    require(torch.equal(b.coupling(bst), torch.zeros(len(x))), "Initial coupling must be exactly zero output")
    return b, bst, blog


def check_scaled_gradients(model, state, log_value, truth):
    model.coupling = model.coupling.double()
    state = state.double()
    log_value = log_value.double()
    truth = torch.tensor(truth, dtype=torch.float64)
    with torch.no_grad():
        model.coupling.head.weight.fill_(.13)
        model.coupling.head.bias.fill_(.04)
    params = tuple(model.coupling.parameters())
    change = model.coupling(state)
    original = head.risk_loss(head.ORIGINAL_RISK, log_value, change, truth, model.loss_scale)
    grads = torch.autograd.grad(original, params)
    change = model.coupling(state)
    scaled = head.risk_loss(head.SCALED_RISK, log_value, change, truth, model.loss_scale)
    scaled_grads = torch.autograd.grad(scaled, params)
    require(torch.allclose(scaled, head.MEMBER_COEFFICIENT * original, atol=0., rtol=0.), "Scaled objective differs")
    for actual, expected in zip(scaled_grads, grads):
        require(torch.allclose(actual, head.MEMBER_COEFFICIENT * expected, atol=1e-14, rtol=1e-12),
                "Scaled parameter gradient is not exactly c times original within floating tolerance")
    return max(float((actual - head.MEMBER_COEFFICIENT * expected).abs().max())
               for actual, expected in zip(scaled_grads, grads))


def check_transformed_target(model, state, log_value, truth, parent):
    state, log_value = state.double(), log_value.double()
    truth = torch.tensor(truth, dtype=torch.float64)
    parent = torch.tensor(parent, dtype=torch.float64)
    params = tuple(model.coupling.parameters())
    change = model.coupling(state)
    exact = head.risk_loss(head.COMPOSED_RISK, log_value, change, truth, model.loss_scale,
                           parent_time=parent, lower=-1e10, upper=1e10)
    exact_grads = torch.autograd.grad(exact, params)
    f0 = torch.exp(torch.clamp(log_value, -25, 25))
    transformed = f0 + (truth - parent) / head.MEMBER_COEFFICIENT
    change = model.coupling(state)
    surrogate = head.MEMBER_COEFFICIENT * torch.abs(head.expert_physical(log_value, change) - transformed).mean() / model.loss_scale
    surrogate_grads = torch.autograd.grad(surrogate, params)
    require(torch.allclose(exact, surrogate, atol=1e-14, rtol=1e-12), "Unclipped transformed-target value identity failed")
    for actual, expected in zip(exact_grads, surrogate_grads):
        require(torch.allclose(actual, expected, atol=1e-14, rtol=1e-12), "Unclipped transformed-target autograd identity failed")
    return float(abs(exact - surrogate).detach())


def check_clip_semantics():
    logs = torch.tensor([-30., -25., 0., 25., 30.], dtype=torch.float64, requires_grad=True)
    changes = torch.tensor([1., 0., .1, 0., -1.], dtype=torch.float64, requires_grad=True)
    predicted = head.expert_physical(logs, changes)
    expected = torch.exp(torch.clamp(logs + changes, -25, 25))
    require(torch.equal(predicted, expected), "Original exp/clamp order changed")
    grad = torch.autograd.grad(predicted.sum(), changes)[0]
    require(grad[0] == 0 and grad[-1] == 0 and grad[1] > 0 and grad[3] > 0, "Log clamp boundary derivative changed")
    parent = torch.tensor([-100., 10., 100.], dtype=torch.float64)
    logs = torch.log(torch.tensor([10., 10., 10.], dtype=torch.float32))
    changes = torch.tensor([.1, .1, .1], dtype=torch.float32, requires_grad=True)
    final, before = head.composed_time(parent, logs, changes, 2., 20.)
    np_delta = (torch.exp(torch.clamp(logs + changes, -25, 25)) - torch.exp(torch.clamp(logs, -25, 25))).detach().numpy()
    np_before = parent.numpy() + head.MEMBER_COEFFICIENT * np_delta
    require(np.array_equal(before.detach().numpy(), np_before), "Composed operation order differs from original NumPy output")
    require(np.array_equal(final.detach().numpy(), np.clip(np_before, 2., 20.)), "FIT final clip differs from NumPy")
    grad = torch.autograd.grad(final.sum(), changes)[0]
    require(grad[0] == 0 and grad[2] == 0 and grad[1] > 0, "Final inactive/active clipping derivative failed")
    try:
        head.risk_loss(head.COMPOSED_RISK, logs, changes, torch.ones(3), 1.,
                       parent_time=parent.clone().requires_grad_(True), lower=2., upper=20.)
    except ValueError:
        pass
    else:
        raise AssertionError("Differentiable parent was accepted")


def check_original_trajectory(cfg, x, y, parent, qx, qparent, names):
    frozen = {"epochs": 10, "coupling": "bilinear", "readout": "direct"}
    exact = head._original.fit_predict(cfg, x, y, parent, qx, qparent, names, head.COUPLING_SEED,
                                      selected_settings=frozen)
    reused = head.fit_predict({**cfg, "risk": head.ORIGINAL_RISK}, x, y, parent, qx, qparent, names,
                              head.COUPLING_SEED, selected_settings=frozen, phase="frozen_outer")
    require(exact["selected_settings"] == reused["selected_settings"] and exact["curves"] == reused["curves"],
            "Actual original-risk settings/curve trajectory changed")
    require(np.array_equal(exact["prediction"], reused["prediction"]) and
            np.array_equal(exact["train_prediction"], reused["train_prediction"]), "Actual original-risk prediction trajectory changed")
    for key, value in exact["model"].coupling.state_dict().items():
        require(torch.equal(value, reused["model"].coupling.state_dict()[key]), "Actual original-risk trained tensor changed")
    try:
        head.fit_predict({**cfg, "risk": head.ORIGINAL_RISK}, x, y, parent, qx, qparent, names,
                         head.COUPLING_SEED, selected_settings={**frozen, "risk": head.COMPOSED_RISK},
                         phase="frozen_outer")
    except ValueError:
        pass
    else:
        raise AssertionError("Original risk accepted contradictory frozen composed-risk settings")


def check_gate_and_api(folder, cfg, x, y, parent, qx, qy, qparent, names):
    binding, meta_path, meta = parent_packet(folder, x, parent)
    fixed = {"epochs": 10, "coupling": "bilinear", "readout": "direct", "risk": head.COMPOSED_RISK,
             "member_coefficient_exact": head.MEMBER_COEFFICIENT_EXACT}
    cfg = {**cfg, "risk": head.COMPOSED_RISK}
    args = (cfg, x, y, parent, qx, qparent, names, head.COUPLING_SEED)
    for provenance in (None, {"complete_calibrated_oof": True}):
        try:
            head.fit_predict(*args, selected_settings=fixed, phase="frozen_outer", fit_parent_provenance=provenance)
        except ValueError:
            pass
        else:
            raise AssertionError("Missing/private-flag-only parent gate was accepted")
    try:
        head.fit_predict(*args, selection_y=qy, selected_settings=fixed,
                         phase="frozen_outer", fit_parent_provenance=binding)
    except ValueError:
        pass
    else:
        raise AssertionError("Frozen outer labels were accepted")
    for label, changed in (("incomplete", {**meta, "complete_calibrated_oof": False}),
                           ("row coverage", {**meta, "row_coverage_once": False}),
                           ("calibration excludes heldout", {**meta, "calibration_teacher_excludes_heldout_rows": False})):
        meta_path.write_text(json.dumps(changed), encoding="utf-8")
        changed_binding = {**binding, "metadata_sha256": head.file_sha256(meta_path)}
        try:
            head.validate_fit_parent(parent, x, changed_binding)
        except ValueError:
            pass
        else:
            raise AssertionError("Incomplete " + label + " was accepted")
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    binding["metadata_sha256"] = head.file_sha256(meta_path)
    ready_path = Path(meta["ready_path"])
    ready = json.loads(ready_path.read_text(encoding="utf-8"))
    for field, bad_value in (("status", "RUNNING"), ("required_job_count", 377),
                             ("completed_job_count", 377), ("all_required_jobs_complete", False),
                             ("blind_artifact_gate_passed", False)):
        ready_path.write_text(json.dumps({**ready, field: bad_value}), encoding="utf-8")
        meta_path.write_text(json.dumps({**meta, "ready_sha256": head.file_sha256(ready_path)}), encoding="utf-8")
        changed_binding = {**binding, "metadata_sha256": head.file_sha256(meta_path)}
        try:
            head.validate_fit_parent(parent, x, changed_binding)
        except ValueError:
            pass
        else:
            raise AssertionError("Incomplete READY field was accepted: " + field)
    ready_path.write_text(json.dumps(ready), encoding="utf-8")
    meta_path.write_text(json.dumps({**meta, "ready_sha256": head.file_sha256(ready_path)}), encoding="utf-8")
    binding["metadata_sha256"] = head.file_sha256(meta_path)
    for changed_parent, changed_x, changed_binding in (
        (parent[::-1], x, binding), (parent, x + .001, binding),
        (parent, x, {**binding, "fit_ids": binding["fit_ids"][::-1]}),
        (parent, x, {**binding, "expected_sources": {"different_current_source": "1" * 64}})):
        try:
            head.validate_fit_parent(changed_parent, changed_x, changed_binding)
        except ValueError:
            pass
        else:
            raise AssertionError("Changed FIT order/values were accepted")
    result = head.fit_predict(*args, selected_settings=fixed, phase="frozen_outer", fit_parent_provenance=binding)
    require(result["selected_settings"] == fixed and len(result["curves"]) == 1, "Fixed checkpoint API changed")
    require(result["parent_binding"] is not None and result["immutable_reference_sha256"], "Reference/parent evidence missing")
    require(np.array_equal(result["prediction"][:, 0], qparent[:, 0]), "Iron was changed")
    before = result["model"].predict(qx, qparent)
    file = folder / "synthetic_head.joblib"
    result["model"].save(file)
    restored = head.ComposedRiskHead.load(file)
    require(np.array_equal(before, restored.predict(qx, qparent)), "Saved composed head inference changed")
    grouping = np.concatenate([restored.predict(qx[:2], qparent[:2]), restored.predict(qx[2:], qparent[2:])])
    require(np.array_equal(before, grouping), "Query grouping changed inference")
    require(all(not p.requires_grad and p.grad is None for p in result["model"].original.parameters()), "Warm reference received gradients")
    inner = head.fit_predict(*args, selection_y=qparent.copy(), fit_parent_provenance=binding)
    require([row["epoch"] for row in inner["curves"]] == list(range(10, 121, 10)), "Inner checkpoint schedule changed")
    require(inner["selected_iterations"] == 0 and np.array_equal(inner["prediction"], qparent), "Epoch0 baseline was not retained")
    scaled_fixed = {**fixed, "risk": head.SCALED_RISK}
    scaled = head.fit_predict({**cfg, "risk": head.SCALED_RISK}, x, y, parent, qx, qparent, names,
                             head.COUPLING_SEED, selected_settings=scaled_fixed, phase="frozen_outer")
    require(scaled["selected_settings"] == scaled_fixed and scaled["parent_binding"] is None,
            "Fixed scaled-risk API differs")
    return result


def check_unlabelled_training(folder, cfg, x, y, parent, qx, qparent, names):
    signature = inspect.signature(head.fit_train_unlabelled)
    forbidden = {"selection_y", "query_y", "outer_y", "selected_settings"}
    require(not forbidden.intersection(signature.parameters), "Label-blind API contains target/selection parameters")
    require(not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()), "Label-blind API has arbitrary keyword input")
    tree = ast.parse(inspect.getsource(head.fit_train_unlabelled))
    require(not any(isinstance(node, ast.Name) and node.id in forbidden for node in ast.walk(tree)), "Label-blind body/closure references query targets")
    closure = inspect.getclosurevars(head.fit_train_unlabelled)
    require(not forbidden.intersection(set(closure.nonlocals) | set(closure.globals)), "Label-blind closure captures query targets")
    require(not any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "fit_predict" for node in ast.walk(tree)), "New API calls a deprecated selector")
    try:
        head.fit_train_unlabelled(cfg, x, y, parent, qx, qparent, names, head.COUPLING_SEED, selection_y=np.ones_like(qparent))
    except TypeError:
        pass
    else:
        raise AssertionError("Query targets entered the new API")
    try:
        head.fit_train_unlabelled({**cfg, "risk": head.SCALED_RISK, "unrecognised_truth": np.ones_like(qparent)},
                                 x, y, parent, qx, qparent, names, head.COUPLING_SEED)
    except ValueError:
        pass
    else:
        raise AssertionError("Config allowed an extra truth carrier")
    original = head._original.fit_predict(cfg, x, y, parent, qx, qparent, names, head.COUPLING_SEED,
                                        selected_settings={"epochs": 2, "coupling": "bilinear", "readout": "direct"})
    two = head.fit_train_unlabelled({**cfg, "risk": head.ORIGINAL_RISK}, x, y, parent, qx, qparent, names,
                                    head.COUPLING_SEED, phase="engineering_two_epoch", fixed_epochs=2)
    require(two["checkpoint_epochs"] == [0, 1, 2], "Engineering checkpoint schedule differs")
    require(np.array_equal(original["prediction"], two["prediction"]), "Label-blind original two-epoch query prediction differs")
    for key, value in original["model"].coupling.state_dict().items():
        require(torch.equal(value, two["model"].coupling.state_dict()[key]), "Label-blind original two-epoch update differs")
    records = []
    saved = folder / "unlabelled_checkpoint_models"
    saved.mkdir()

    def archive(model, prediction, row, training_state):
        file = saved / (str(row["epoch"]) + ".joblib")
        model.save(file)
        restored = head.ComposedRiskHead.load(file)
        require(np.array_equal(prediction, restored.predict(qx, qparent)), "Unlabelled checkpoint save/load differs")
        require(not forbidden.intersection(model.__dict__) and not forbidden.intersection(model.config), "Saved checkpoint contains query target/selection state")
        records.append({"epoch": row["epoch"], "hash": row["coupling_state_sha256"],
                        "state": copy.deepcopy(model.coupling.state_dict()), "prediction": prediction.copy()})

    scaled_cfg = {**cfg, "risk": head.SCALED_RISK}
    scaled = head.fit_train_unlabelled(scaled_cfg, x, y, parent, qx, qparent, names, head.COUPLING_SEED,
                                      checkpoint_callback=archive)
    expected = [0] + list(range(10, 121, 10))
    require(scaled["checkpoint_epochs"] == expected == [r["epoch"] for r in records], "Unlabelled continuous checkpoint schedule differs")
    require(len(scaled["curves"]) == 13 and scaled["optimizer_steps"] == 120 and scaled["completed_epochs"] == 120,
            "Continuous optimizer allocation changed")
    require(np.array_equal(records[0]["prediction"], qparent), "Initial unlabelled checkpoint must retain epoch0 parent")
    require(not forbidden.intersection(scaled), "Unlabelled output contains query target/selection state")
    require(scaled["model"].epochs == 120, "Final model was selected or reset")
    prefix = head.fit_predict(scaled_cfg, x, y, parent, qx, qparent, names, head.COUPLING_SEED,
                              selected_settings={"epochs": 10, "coupling": "bilinear", "readout": "direct",
                                                 "risk": head.SCALED_RISK, "member_coefficient_exact": "59/1120"},
                              phase="frozen_outer")
    for key, value in prefix["model"].coupling.state_dict().items():
        require(torch.equal(value, records[1]["state"][key]), "Checkpoint is not the true original update-stream prefix")
    perturb = head.fit_train_unlabelled(scaled_cfg, x, y, parent, qx + 17., qparent + 50., names, head.COUPLING_SEED)
    require([r["coupling_state_sha256"] for r in scaled["curves"]] == [r["coupling_state_sha256"] for r in perturb["curves"]],
            "Query features or parent changed the optimizer checkpoint trajectory")
    require(scaled["immutable_reference_sha256"] == perturb["immutable_reference_sha256"] and scaled["curves"] == perturb["curves"],
            "Query perturbation changed FIT references or training diagnostics")
    binding, _, _ = parent_packet(folder, x, parent)
    strict = head.fit_train_unlabelled({**cfg, "risk": head.COMPOSED_RISK}, x, y, parent, qx, qparent, names,
                                      head.COUPLING_SEED, fit_parent_provenance=binding)
    require(strict["checkpoint_epochs"] == expected and strict["coupling_initialization_sha256"] == scaled["coupling_initialization_sha256"],
            "Strict continuous checkpoints or paired initialization differ")
    require(strict["parent_binding"] is not None and strict["query_targets_accepted"] is False,
            "Strict parent binding or unlabelled API declaration missing")
    return {"checkpoint_count": 13, "epochs": 120, "optimizer_stream_prefix_exact": True,
            "original_two_epoch_update_exact": True, "query_perturbation_trajectory_exact": True,
            "signature_AST_and_closure_without_query_targets": True, "checkpoint_saved_replay_exact": True,
            "actual_worker_physical_truth_isolation_proved": False}


def check_strict_resume(folder, cfg, x, y, parent, qx, qparent, names):
    """Small real optimizer split: two epochs equal one plus strict resume."""
    parent_binding, _, _ = parent_packet(folder, x, parent)
    caller = {"job_id": "synthetic_resume_only", "runtime_session_sha256": "a" * 64,
              "capsules": {"optimizer_sha256": head.array_sha256(x), "query_sha256": head.array_sha256(qx)}}
    completed = {}
    class SplitStop(RuntimeError):
        pass

    def rehash(value):
        value["training_state_sha256"] = head._training_value_hash({k: v for k, v in value.items() if k != "training_state_sha256"})
        return value

    for risk in (head.ORIGINAL_RISK, head.SCALED_RISK, head.COMPOSED_RISK):
        config = {**cfg, "risk": risk}
        options = dict(phase="engineering_two_epoch", fixed_epochs=2,
                       training_binding=caller, fit_parent_provenance=parent_binding)
        full_points, split_points, resumed_points = [], [], []
        storage = folder / (risk + "_train_state.pt")

        def record(target, stop=False):
            def callback(model, prediction, row, training_state):
                torch.save(training_state, storage)
                transported = torch.load(storage, map_location="cpu", weights_only=True)
                require(head._training_value_hash(transported) == head._training_value_hash(training_state), "Training state transport changed tensors/metadata")
                target.append({"epoch": row["epoch"], "prediction": prediction.copy(),
                               "row": copy.deepcopy(row), "training_state": transported})
                # Verify kernel restores CPU RNG even if archival work consumes it.
                torch.rand(7)
                if stop and row["epoch"] == 1:
                    raise SplitStop("Intentional synthetic interruption after committed epoch1")
            return callback

        full = head.fit_train_unlabelled(config, x, y, parent, qx, qparent, names, head.COUPLING_SEED,
                                        checkpoint_callback=record(full_points), **options)
        try:
            head.fit_train_unlabelled(config, x, y, parent, qx, qparent, names, head.COUPLING_SEED,
                                      checkpoint_callback=record(split_points, stop=True), **options)
        except SplitStop:
            pass
        else:
            raise AssertionError("Synthetic checkpoint interruption did not occur")
        require([p["epoch"] for p in split_points] == [0, 1], "Interrupted run did not preserve exactly its committed prefix")
        middle = split_points[-1]["training_state"]
        torch.manual_seed(999)  # Reconstruction must restore stored RNG, not this caller seed.
        resumed = head.fit_train_unlabelled(config, x, y, parent, qx, qparent, names, head.COUPLING_SEED,
                                           resume_state=middle, checkpoint_callback=record(resumed_points), **options)
        require([p["epoch"] for p in resumed_points] == [2], "Resume duplicated a committed checkpoint or skipped the next epoch")
        for expected, actual in zip(full_points, split_points + resumed_points):
            require(expected["row"] == actual["row"] and np.array_equal(expected["prediction"], actual["prediction"]), "Split checkpoint curves/predictions differ")
            require(head._training_value_hash(expected["training_state"]) == head._training_value_hash(actual["training_state"]), "Split optimizer/weights/NumPy/Torch state is not bit exact")
        require(full["curves"] == resumed["curves"] and np.array_equal(full["prediction"], resumed["prediction"]), "Split final curves/prediction differs")
        require(head._training_value_hash(full["training_state"]) == head._training_value_hash(resumed["training_state"]), "Split final state differs")
        for name, value in full["model"].coupling.state_dict().items():
            require(torch.equal(value, resumed["model"].coupling.state_dict()[name]), "Split final coupling tensor differs")
        from_zero = head.fit_train_unlabelled(config, x, y, parent, qx, qparent, names, head.COUPLING_SEED,
                                             resume_state=split_points[0]["training_state"], **options)
        require(head._training_value_hash(from_zero["training_state"]) == head._training_value_hash(full["training_state"]), "Resume epoch0 did not continue the real empty AdamW state")
        end_callbacks = []
        at_end = head.fit_train_unlabelled(config, x, y, parent, qx, qparent, names, head.COUPLING_SEED,
                                          resume_state=full["training_state"], checkpoint_callback=lambda *args: end_callbacks.append(args), **options)
        require(not end_callbacks and at_end["curves"] == full["curves"] and head._training_value_hash(at_end["training_state"]) == head._training_value_hash(full["training_state"]), "Completed-state resume re-emitted or optimized")
        invalid = []
        changed_source = copy.deepcopy(middle)
        changed_source["binding"]["source_bindings"]["head_source_sha256"] = "f" * 64
        invalid.append((config, x, y, parent, options, rehash(changed_source)))
        changed_config = copy.deepcopy(middle)
        changed_config["binding"]["config"]["gradient_clip"] = 3.
        invalid.append((config, x, y, parent, options, rehash(changed_config)))
        changed_weight = copy.deepcopy(middle)
        first = next(iter(changed_weight["coupling_weights"]))
        changed_weight["coupling_weights"][first].view(-1)[0] += .1
        invalid.append((config, x, y, parent, options, rehash(changed_weight)))
        changed_moments = copy.deepcopy(middle)
        first = next(iter(changed_moments["optimizer_state_dict"]["state"]))
        changed_moments["optimizer_state_dict"]["state"][first]["exp_avg"].view(-1)[0] += .1
        invalid.append((config, x, y, parent, options, rehash(changed_moments)))
        invalid.append((config, x + .001, y, parent, options, middle))
        invalid.append((config, x, y + .001, parent, options, middle))
        invalid.append((config, x, y, parent, {**options, "training_binding": {**caller, "runtime_session_sha256": "b" * 64}}, middle))
        invalid.append((config, x, y, parent, {**options, "phase": "inner_train", "fixed_epochs": 120}, middle))
        for bad_config, bad_x, bad_y, bad_parent, bad_options, saved_state in invalid:
            try:
                head.fit_train_unlabelled(bad_config, bad_x, bad_y, bad_parent, qx, qparent, names,
                                          head.COUPLING_SEED, resume_state=saved_state, **bad_options)
            except ValueError:
                pass
            else:
                raise AssertionError("Changed config/source/FIT/weights/moments/packet/phase resume was accepted")
        completed[risk] = {"full2_equals_1_plus_resume1": True, "all_checkpoint_tensors_and_moments_exact": True,
                           "NumPy_and_Torch_CPU_RNG_exact": True, "curves_and_predictions_exact": True,
                           "resume0_empty_optimizer_exact": True, "completed_resume_no_reemit_no_updates": True,
                           "torch_weights_only_transport_exact": True, "callback_RNG_restored": True,
                           "changed_config_source_FIT_weights_moments_packet_phase_rejected": True}
    return {"passed": True, "synthetic_only": True, "split_epochs": "2=1+resume1",
            "risks": completed, "actual_worker_physical_truth_isolation_proved": False}


def main():
    torch.set_num_threads(1)
    checks = []
    require(head.file_sha256(ACTUAL_SOURCE) == head.ORIGINAL_SOURCE_SHA256 == head.file_sha256(head._original_path),
            "Actual original source and copied source are not byte equal")
    checks.append("Byte-exact actual C063 source reuse")
    with tempfile.TemporaryDirectory(prefix="tiny_synthetic_", dir=HERE) as temporary:
        folder = Path(temporary)
        cfg, x, y, parent, qx, qy, qparent, names = prepared_synthetic_warm(folder)
        model, state, logs = check_initialization(cfg, x, y, names)
        checks.append("Same warm/state/normalization/coupling initialization; zero output")
        scaled_error = check_scaled_gradients(model, state, logs, y[:, 1])
        checks.append("Scaled-risk value and c-times parameter autograd")
        transformed_error = check_transformed_target(model, state, logs, y[:, 1], parent[:, 1])
        checks.append("Unclipped exact composed value and transformed-target autograd identity")
        check_clip_semantics()
        checks.append("Original log exp/clamp, final FIT clip and derivative semantics; constant parent")
        check_original_trajectory(cfg, x, y, parent, qx, qparent, names)
        checks.append("10-epoch tiny original-risk source trajectory is bit exact")
        result = check_gate_and_api(folder, cfg, x, y, parent, qx, qy, qparent, names)
        checks.append("Private provenance/complete-calibrated gate fail-closed; order and hash binding")
        checks.append("Frozen outer rejects labels; 10-epoch synthetic fixed refit; reference remains frozen")
        checks.append("Saved model replay, grouped query invariance and unchanged Iron")
        checks.append("All READY completion/blind fields fail closed; fixed scaled API; 120-epoch tiny inner schedule and epoch0 baseline")
        unlabelled = check_unlabelled_training(folder, cfg, x, y, parent, qx, qparent, names)
        checks.append("New API signature/AST/closure excludes query targets and selection state; config allowlist rejects extra truth carriers")
        checks.append("New label-blind original two-epoch update stream exactly matches actual source")
        checks.append("Single continuous optimizer/RNG produces 13 checkpoints; checkpoint10 is exact original scaled update prefix")
        checks.append("All checkpoints saved/replayed exactly; query perturbation leaves every optimizer checkpoint and FIT diagnostic unchanged")
        strict_resume = check_strict_resume(folder, cfg, x, y, parent, qx, qparent, names)
        checks.append("Strict actual optimizer/RNG resume: full2 equals interrupt1 plus resume1 at every point for original/scaled/strict risks")
        checks.append("Resume0/end exact; callback RNG isolated; weights-only state transport; changed config/source/FIT/weights/moments/packet/phase fail closed")
    report = {"schema": "C063_composed_head_tiny_synthetic_checks_v1", "status": "synthetic_checks_passed_source_only",
              "head_READY": False, "source_frozen": False, "official_rows_loaded": False,
              "new_real_data_optimizer_started": False, "GPU_used": False,
              "warm_training_started": False, "prepared_synthetic_warm_only": True,
              "synthetic_fit_rows": 12, "synthetic_query_rows": 5,
              "coefficient_exact": head.MEMBER_COEFFICIENT_EXACT, "coupling_seed": head.COUPLING_SEED,
              "checks": checks, "scaled_gradient_max_abs_error": scaled_error,
              "transformed_target_loss_abs_error": transformed_error,
              "legacy_checks_are_mathematics_not_actual_worker_physical_truth_proof": True,
              "unlabelled_continuous_training_gate_passed": True,
              "strict_optimizer_RNG_resume_gate_passed": True,
              "strict_optimizer_RNG_resume_checks": strict_resume,
              "unlabelled_API_synthetic_checks": unlabelled,
              "actual_worker_physical_truth_isolation_proved": False,
              "strict_synthetic_curve": result["curves"],
              "source_sha256": {p.name: head.file_sha256(p) for p in
                                (HERE / "composed_risk_head.py", HERE / "warm_channel_coupling_original.py", Path(__file__))}}
    (HERE / "SYNTHETIC_CHECKS.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": report["status"], "checks": len(checks),
                      "scaled_gradient_max_abs_error": scaled_error,
                      "transformed_target_loss_abs_error": transformed_error,
                      "report": str(HERE / "SYNTHETIC_CHECKS.json")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
