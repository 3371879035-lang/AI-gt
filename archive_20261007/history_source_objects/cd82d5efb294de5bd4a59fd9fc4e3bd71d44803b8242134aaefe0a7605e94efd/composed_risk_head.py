"""Label-blind continuous C063 training with fixed W07 risk checkpoints.

The topology, warm reference, optimizer and checkpoints are fixed. This module
does not assemble teachers, read metric truth, launch jobs or declare readiness.
The new training API receives FIT targets only. Query predictions are archived
at fixed checkpoints; an independent process is responsible for later metrics.
The legacy selection API remains deprecated for historical synthetic equality.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
from torch import nn


MEMBER_COEFFICIENT = 59 / 1120
MEMBER_COEFFICIENT_EXACT = "59/1120"
COUPLING_SEED = 261001
WARM_SEED = 260975
MAX_EPOCHS = 120
ORIGINAL_RISK = "actual_C063_single_expert_risk"
SCALED_RISK = "coefficient_scaled_single_expert_risk"
COMPOSED_RISK = "strict_OOF_W07_composed_output_risk"
ORIGINAL_SOURCE_SHA256 = "4515dd7323713d52720a1b7261f9cf955dc4eea7e6a4a8f7ec93b83754f5ad0c"


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha256(value):
    a = np.ascontiguousarray(value)
    h = hashlib.sha256()
    h.update(a.dtype.str.encode())
    h.update(json.dumps(list(a.shape), separators=(",", ":")).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def ids_sha256(values):
    content = json.dumps([str(v) for v in values], ensure_ascii=False,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(content).hexdigest()


_original_path = Path(__file__).with_name("warm_channel_coupling_original.py")
if file_sha256(_original_path) != ORIGINAL_SOURCE_SHA256:
    raise ValueError("The byte-exact actual C063 original source changed")
_spec = importlib.util.spec_from_file_location("_composed_actual_c063_original", _original_path)
_original = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_original)
ChannelCoupling = _original.ChannelCoupling


def _risk_id(config):
    aliases = {"coefficient_scaled_single_expert": SCALED_RISK,
               "strict_W07_OOF_composed_output": COMPOSED_RISK}
    risk = config.get("risk", ORIGINAL_RISK)
    risk = aliases.get(risk, risk)
    if risk not in (ORIGINAL_RISK, SCALED_RISK, COMPOSED_RISK):
        raise ValueError("Unknown fixed C063 risk")
    return risk


def _validate_config(config, seed):
    if int(seed) != COUPLING_SEED:
        raise ValueError("C063 coupling seed is fixed at 261001")
    if config.get("coupling") != "bilinear" or config.get("readout") != "direct":
        raise ValueError("Only the unchanged C063 bilinear rank4/direct graph is allowed")
    if config.get("member_coefficient") != MEMBER_COEFFICIENT:
        raise ValueError("The W07 member coefficient is fixed at exactly 59/1120")
    if config.get("max_epochs", MAX_EPOCHS) != MAX_EPOCHS:
        raise ValueError("The inner run is fixed at 120 epochs")
    for key, expected in (("batch_size", 256), ("learning_rate", .001),
                          ("weight_decay", .01), ("gradient_clip", 2.),
                          ("checkpoint_every", 10)):
        if key in config and config[key] != expected:
            raise ValueError(f"{key} is fixed at {expected}")
    return _risk_id(config)


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def validate_fit_parent(fit_parent, x, provenance):
    """Require private file/role/READY evidence; a naked completeness flag fails.

    The caller supplies its own capsule identities in ``fit_ids``/``fit_idx``.
    They bind the parent order to the supplied FIT x. Teacher row exclusion and
    label-perturbation proofs are performed by the independent cache gate; the
    gate's artifact hashes and claims are checked here before any optimizer.
    """
    if not isinstance(provenance, Mapping):
        raise ValueError("Strict risk requires a private OOF parent provenance binding")
    needed = {"metadata_path", "metadata_sha256", "fit_ids", "fit_idx", "expected_sources"}
    if not needed <= set(provenance):
        raise ValueError("OOF parent binding is missing metadata hash, capsule identities or frozen cache sources")
    meta_path = Path(provenance["metadata_path"])
    if file_sha256(meta_path) != provenance["metadata_sha256"]:
        raise ValueError("OOF parent metadata changed")
    meta = _read_json(meta_path)
    if meta.get("schema") != "strict_calibrated_W07_OOF_v1":
        raise ValueError("Wrong OOF parent recipe")
    for field in ("complete_calibrated_oof", "calibration_teacher_excludes_heldout_rows",
                  "row_coverage_once"):
        if meta.get(field) is not True:
            raise ValueError("Strict complete calibrated OOF gate failed: " + field)
    if not meta.get("raw_roles") or not meta.get("nested_roles") or not meta.get("sources"):
        raise ValueError("Private raw/nested role and source provenance is required")
    expected_sources = provenance["expected_sources"]
    if not isinstance(expected_sources, Mapping) or not expected_sources or meta["sources"] != dict(expected_sources):
        raise ValueError("OOF parent sources differ from the current worker's frozen cache contract")
    ready_path = Path(meta["ready_path"])
    if file_sha256(ready_path) != meta["ready_sha256"]:
        raise ValueError("OOF cache READY artifact changed")
    ready = _read_json(ready_path)
    if ready.get("status") != "READY" or ready.get("sources") != meta["sources"]:
        raise ValueError("Strict calibrated parent cache is not READY for these sources")
    if ready.get("required_job_count") != 378 or ready.get("completed_job_count") != 378:
        raise ValueError("This inner cache recipe requires all 378 jobs to be complete")
    if ready.get("all_required_jobs_complete") is not True or ready.get("blind_artifact_gate_passed") is not True:
        raise ValueError("Strict calibrated cache completion/blind-artifact gate failed")
    parent_path = Path(meta["parent_path"])
    if file_sha256(parent_path) != meta["parent_sha256"]:
        raise ValueError("Strict calibrated OOF parent file changed")
    supplied_ids = np.asarray(provenance["fit_ids"])
    supplied_idx = np.asarray(provenance["fit_idx"])
    supplied_parent = np.asarray(fit_parent)
    if supplied_parent.shape != (len(x), 2) or not np.isfinite(supplied_parent).all():
        raise ValueError("FIT parent must be a finite FIT-row-aligned Nx2 array")
    if supplied_ids.shape != (len(x),) or supplied_idx.shape != (len(x),):
        raise ValueError("FIT capsule identities have the wrong shape")
    if len(set(map(str, supplied_ids))) != len(x) or len(np.unique(supplied_idx)) != len(x):
        raise ValueError("FIT identities must each appear once")
    if meta["fit_rows"] != len(x) or meta["fit_ids_sha256"] != ids_sha256(supplied_ids):
        raise ValueError("FIT parent ID order differs from the current capsule")
    if meta["fit_indices_sha256"] != array_sha256(supplied_idx):
        raise ValueError("FIT parent global indices differ from the current capsule")
    if meta["fit_x_sha256"] != array_sha256(x):
        raise ValueError("FIT parent features differ from the current capsule")
    with np.load(parent_path, allow_pickle=False) as packet:
        if set(packet.files) != {"fit_ids", "fit_idx", "parent"}:
            raise ValueError("Parent packet must contain only identities and parent, without labels")
        for field, supplied in (("fit_ids", supplied_ids), ("fit_idx", supplied_idx),
                                ("parent", supplied_parent)):
            actual = packet[field]
            if actual.dtype != supplied.dtype or actual.shape != supplied.shape or not np.array_equal(actual, supplied):
                raise ValueError("Supplied FIT " + field + " differs from the bound parent packet")
    if "parent_array_sha256" in meta and meta["parent_array_sha256"] != array_sha256(supplied_parent):
        raise ValueError("FIT parent array hash changed")
    return {"metadata_sha256": provenance["metadata_sha256"],
            "parent_sha256": meta["parent_sha256"], "ready_sha256": meta["ready_sha256"],
            "fit_ids_sha256": meta["fit_ids_sha256"],
            "fit_indices_sha256": meta["fit_indices_sha256"],
            "fit_x_sha256": meta["fit_x_sha256"],
            "parent_array_sha256": array_sha256(supplied_parent)}


def expert_physical(log_value, change):
    """Exact original operation order; clamp is applied in log space."""
    return torch.exp(torch.clamp(log_value + change, -25, 25))


def composed_time(parent_time, log_value, change, lower, upper):
    f_theta = expert_physical(log_value, change)
    f0 = torch.exp(torch.clamp(log_value, -25, 25))
    # Parent is float64, while the actual C063 difference/coefficient product
    # remains float32. This matches its NumPy deployment operation order.
    before_clip = parent_time + MEMBER_COEFFICIENT * (f_theta - f0)
    return torch.clamp(before_clip, lower, upper), before_clip


def risk_loss(risk, log_value, change, truth, loss_scale, *, parent_time=None,
              lower=None, upper=None):
    f_theta = expert_physical(log_value, change)
    if risk == ORIGINAL_RISK:
        return torch.abs(f_theta - truth).mean() / loss_scale
    if risk == SCALED_RISK:
        return MEMBER_COEFFICIENT * (torch.abs(f_theta - truth).mean() / loss_scale)
    if risk == COMPOSED_RISK:
        if parent_time is None or parent_time.requires_grad:
            raise ValueError("The OOF parent must be a constant tensor")
        final, _ = composed_time(parent_time, log_value, change, lower, upper)
        return torch.abs(final - truth).mean() / loss_scale
    raise ValueError("Unknown fixed C063 risk")


def _reference_hash(model, state, log_value):
    h = hashlib.sha256()
    for name, value in model.original.state_dict().items():
        h.update(name.encode("utf-8"))
        h.update(array_sha256(value.detach().cpu().numpy()).encode())
    for name, value in model.checkpoint["state_dict"].items():
        h.update(("checkpoint:" + name).encode("utf-8"))
        h.update(array_sha256(value).encode())
    for value in (model.checkpoint["center"], model.checkpoint["scale"],
                  state.detach().cpu().numpy(), log_value.detach().cpu().numpy(),
                  [model.loss_scale, model.lower, model.upper]):
        h.update(array_sha256(value).encode())
    return h.hexdigest()


class ComposedRiskHead(_original.WarmChannelCoupling):
    """Reuse actual C063 construction, normalization, reference and prediction."""

    def initialize(self, x, y):
        state, log_value = super().initialize(x, y)
        if self.checkpoint["seed"] != WARM_SEED:
            raise ValueError("Expected the own-FIT warm member seed 260975")
        for value in self.checkpoint["state_dict"].values():
            value.setflags(write=False)
        if state.requires_grad or log_value.requires_grad:
            raise ValueError("Warm references must be frozen tensors")
        return state, log_value


WarmChannelCoupling = ComposedRiskHead


def _coupling_hash(model):
    return hashlib.sha256("".join(
        name + array_sha256(value.detach().cpu().numpy())
        for name, value in model.coupling.state_dict().items()).encode()).hexdigest()


def _training_value_hash(value):
    """Canonical integrity hash for pure CPU tensors/Python state metadata."""
    digest = hashlib.sha256()
    def visit(item):
        if isinstance(item, torch.Tensor):
            digest.update(b"tensor:")
            digest.update(array_sha256(item.detach().cpu().numpy()).encode())
        elif isinstance(item, Mapping):
            digest.update(b"dict:")
            for key in sorted(item, key=lambda v: (type(v).__name__, str(v))):
                visit(key)
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update((type(item).__name__ + ":" + str(len(item))).encode())
            for child in item:
                visit(child)
        elif item is None or isinstance(item, (str, bool, int, float)):
            digest.update((type(item).__name__ + ":").encode())
            digest.update(json.dumps(item, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8"))
        else:
            raise TypeError("Training state must contain only CPU tensors and Python metadata")
    visit(value)
    return digest.hexdigest()


def _caller_training_binding(value):
    value = {} if value is None else value
    if not isinstance(value, Mapping):
        raise TypeError("Caller training binding must be a hash/identity mapping")
    forbidden = {"selection_y", "query_y", "outer_y", "metric_truth", "query_truth", "selected_settings"}
    def validate(item):
        if isinstance(item, Mapping):
            for key, child in item.items():
                if not isinstance(key, str) or key.lower() in forbidden:
                    raise ValueError("Targets or selection state cannot enter caller training binding")
                validate(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                validate(child)
        elif item is None or isinstance(item, (str, bool, int)):
            return
        else:
            raise TypeError("Caller training binding admits identities/hashes, never target arrays/tensors/floats")
    validate(value)
    return copy.deepcopy(dict(value))


def _resume_optimizer_gate(saved, optimizer, model, steps):
    expected = optimizer.state_dict()
    if not isinstance(saved, Mapping) or set(saved) != {"state", "param_groups"} or saved["param_groups"] != expected["param_groups"]:
        raise ValueError("Saved AdamW parameter ordering or hyperparameters changed")
    ids = [value for group in expected["param_groups"] for value in group["params"]]
    parameters = [p for group in optimizer.param_groups for p in group["params"]]
    if steps == 0:
        if saved["state"]:
            raise ValueError("Epoch0 AdamW state must be empty")
        return
    if set(saved["state"]) != set(ids):
        raise ValueError("Saved AdamW moments do not cover every coupling parameter")
    for identity, parameter in zip(ids, parameters):
        moment = saved["state"][identity]
        if set(moment) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError("Saved AdamW moment schema changed")
        counter = moment["step"]
        if not isinstance(counter, torch.Tensor) or counter.device.type != "cpu" or counter.ndim != 0 or float(counter) != steps:
            raise ValueError("Saved AdamW step differs from the completed FIT updates")
        for key in ("exp_avg", "exp_avg_sq"):
            tensor = moment[key]
            if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu" or tensor.dtype != parameter.dtype or tensor.shape != parameter.shape or not torch.isfinite(tensor).all():
                raise ValueError("Saved AdamW tensor shape/dtype/device/value changed")
        if (moment["exp_avg_sq"] < 0).any():
            raise ValueError("Saved AdamW squared moments cannot be negative")


def fit_train_unlabelled(config, x, y, fit_parent, qx, qparent, names, seed,
                         *, phase="inner_train", fixed_epochs=120,
                         checkpoint_callback=None, fit_parent_provenance=None,
                         resume_state=None, training_binding=None):
    """One continuous optimizer/RNG stream; archive label-blind checkpoints.

    Production inner training emits epoch0,10,...,120. The engineering phase
    permits only two epochs, including the actual original-risk equality check.
    The callback receives ``(model, prediction, curve_row, training_state)``;
    it must not mutate trainable weights, warm tensors or FIT normalization.
    No selected model or metric is computed by this interface.
    """
    config = dict(config)
    allowed = {"risk", "coupling", "readout", "max_epochs", "member_coefficient",
               "warm_checkpoint_path", "warm_checkpoint_sha256", "warm_source_path",
               "warm_source_sha256", "batch_size", "learning_rate", "weight_decay",
               "gradient_clip", "checkpoint_every"}
    if set(config) - allowed:
        raise ValueError("Unknown config fields cannot enter label-blind training")
    risk = _validate_config(config, seed)
    if isinstance(fixed_epochs, bool) or not isinstance(fixed_epochs, (int, np.integer)):
        raise ValueError("Fixed epochs must be an integer")
    if phase == "inner_train":
        if fixed_epochs != 120 or risk not in (SCALED_RISK, COMPOSED_RISK):
            raise ValueError("Only the two new risks with a fixed 120-epoch inner budget are allowed")
    elif phase == "engineering_two_epoch":
        if fixed_epochs != 2:
            raise ValueError("The engineering check is limited to exactly two epochs")
    else:
        raise ValueError("Unknown label-blind training phase")
    if checkpoint_callback is not None and not callable(checkpoint_callback):
        raise TypeError("Checkpoint callback must be callable")
    x, y, qx, qparent = (np.asarray(v) for v in (x, y, qx, qparent))
    if x.ndim != 2 or qx.ndim != 2 or x.shape[1] != qx.shape[1] or len(names) != x.shape[1]:
        raise ValueError("Expected aligned FIT/query feature matrices")
    if y.shape != (len(x), 2) or qparent.shape != (len(qx), 2) or not len(x) or not len(qx):
        raise ValueError("Expected nonempty FIT y and Nx2 query parent")
    if not all(np.isfinite(v).all() for v in (x, y, qx, qparent)) or (y[:, 1] <= 0).any():
        raise ValueError("FIT/query values must be finite and FIT Time strictly positive")
    if fit_parent is not None:
        fit_parent = np.asarray(fit_parent)
        if fit_parent.shape != y.shape or not np.isfinite(fit_parent).all():
            raise ValueError("Expected finite FIT-parent matrix")
    binding = validate_fit_parent(fit_parent, x, fit_parent_provenance) if risk == COMPOSED_RISK or fit_parent_provenance is not None else None
    model = ComposedRiskHead(config, names, seed)
    state, log_value = model.initialize(x, y)
    reference_hash = _reference_hash(model, state, log_value)
    initialization_hash = _coupling_hash(model)
    truth = torch.tensor(y[:, 1], dtype=torch.float64 if risk == COMPOSED_RISK else torch.float32)
    parent_time = torch.tensor(fit_parent[:, 1], dtype=torch.float64) if fit_parent is not None else None
    optimizer = torch.optim.AdamW(model.coupling.parameters(), lr=.001, weight_decay=.01)
    random = np.random.default_rng(seed)
    curves, checkpoint_epochs = [], []
    gradient_norms, clip_events = [], []
    optimizer_steps = 0
    caller_binding = _caller_training_binding(training_binding)
    normalization = {"warm_center": [float(v) for v in model.checkpoint["center"]],
                     "warm_scale": [float(v) for v in model.checkpoint["scale"]],
                     "loss_scale": model.loss_scale, "lower": model.lower, "upper": model.upper}
    exact_binding = {"config": config, "seed": int(seed), "names": [str(v) for v in names],
                     "phase": phase, "fixed_epochs": int(fixed_epochs), "risk": risk,
                     "source_bindings": {"head_source_sha256": file_sha256(__file__),
                                         "original_source_sha256": ORIGINAL_SOURCE_SHA256,
                                         "warm_source_sha256": config["warm_source_sha256"],
                                         "warm_checkpoint_sha256": config["warm_checkpoint_sha256"]},
                     "array_bindings": {"FIT_x": array_sha256(x), "FIT_y": array_sha256(y),
                                        "FIT_parent": array_sha256(fit_parent) if fit_parent is not None else None,
                                        "query_x": array_sha256(qx), "query_parent": array_sha256(qparent)},
                     "parent_binding": binding, "training_binding": caller_binding,
                     "normalization": normalization, "immutable_reference_sha256": reference_hash,
                     "coupling_initialization_sha256": initialization_hash,
                     "runtime_versions": {"torch": str(torch.__version__), "numpy": str(np.__version__)},
                     "numpy_bit_generator": type(random.bit_generator).__name__}
    completed_epoch = 0

    def capture(epoch):
        payload = {"schema": "C063_unlabelled_training_state_v1", "completed_epoch": epoch,
                   "optimizer_steps": optimizer_steps, "training_binding": copy.deepcopy(caller_binding),
                   "binding": copy.deepcopy(exact_binding),
                   "coupling_weights": {k: v.detach().cpu().clone() for k, v in model.coupling.state_dict().items()},
                   "coupling_state_sha256": _coupling_hash(model),
                   "optimizer_state_dict": copy.deepcopy(optimizer.state_dict()),
                   "numpy_rng_state": copy.deepcopy(random.bit_generator.state),
                   "torch_cpu_rng_state": torch.get_rng_state().clone(),
                   "curves": copy.deepcopy(curves), "checkpoint_epochs": list(checkpoint_epochs)}
        payload["training_state_sha256"] = _training_value_hash(payload)
        return payload

    if resume_state is not None:
        if not isinstance(resume_state, Mapping) or resume_state.get("schema") != "C063_unlabelled_training_state_v1":
            raise ValueError("Wrong strict resume state schema")
        required = {"schema", "completed_epoch", "optimizer_steps", "training_binding", "binding", "coupling_weights",
                    "coupling_state_sha256", "optimizer_state_dict", "numpy_rng_state", "torch_cpu_rng_state", "curves",
                    "checkpoint_epochs", "training_state_sha256"}
        if set(resume_state) != required or _training_value_hash({k: v for k, v in resume_state.items() if k != "training_state_sha256"}) != resume_state["training_state_sha256"]:
            raise ValueError("Resume state integrity hash/schema changed")
        if resume_state["binding"] != exact_binding or resume_state["training_binding"] != caller_binding:
            raise ValueError("Resume source/config/FIT/packet/reference/normalization/caller binding changed")
        completed_epoch = resume_state["completed_epoch"]
        if isinstance(completed_epoch, bool) or not isinstance(completed_epoch, int) or not 0 <= completed_epoch <= fixed_epochs:
            raise ValueError("Resume epoch is outside the fixed training scope")
        expected_prefix = list(range(completed_epoch + 1)) if phase == "engineering_two_epoch" else [0] + list(range(10, completed_epoch + 1, 10))
        if (phase == "inner_train" and completed_epoch % 10) or resume_state["checkpoint_epochs"] != expected_prefix:
            raise ValueError("Resume must use a complete committed checkpoint prefix")
        optimizer_steps = completed_epoch * int(np.ceil(len(x) / 256))
        if resume_state["optimizer_steps"] != optimizer_steps or len(resume_state["curves"]) != len(expected_prefix):
            raise ValueError("Resume update count or curve prefix differs")
        curves = copy.deepcopy(resume_state["curves"])
        checkpoint_epochs = list(expected_prefix)
        for row, expected_epoch in zip(curves, expected_prefix):
            if row["epoch"] != expected_epoch or row["risk"] != risk or row["immutable_reference_sha256"] != reference_hash or row["optimizer_steps_at_checkpoint"] != expected_epoch * int(np.ceil(len(x) / 256)):
                raise ValueError("Resume curve does not match this FIT update prefix")
        if curves[0]["coupling_state_sha256"] != initialization_hash:
            raise ValueError("Resume prefix did not start from the exact fixed initializer")
        for key, value in (("optimizer_state_sha256", resume_state["optimizer_state_dict"]),
                           ("numpy_rng_state_sha256", resume_state["numpy_rng_state"]),
                           ("torch_cpu_rng_state_sha256", resume_state["torch_cpu_rng_state"])):
            if curves[-1].get(key) != _training_value_hash(value):
                raise ValueError("Resume optimizer/RNG differs from the committed last curve")
        current_weights = model.coupling.state_dict()
        if set(resume_state["coupling_weights"]) != set(current_weights):
            raise ValueError("Saved coupling parameter names changed")
        for name, expected in current_weights.items():
            saved = resume_state["coupling_weights"][name]
            if not isinstance(saved, torch.Tensor) or saved.device.type != "cpu" or saved.dtype != expected.dtype or saved.shape != expected.shape or not torch.isfinite(saved).all():
                raise ValueError("Saved coupling weights changed shape/dtype/device/value")
        _resume_optimizer_gate(resume_state["optimizer_state_dict"], optimizer, model, optimizer_steps)
        if resume_state["numpy_rng_state"].get("bit_generator") != exact_binding["numpy_bit_generator"]:
            raise ValueError("Saved NumPy RNG type changed")
        cpu_rng = resume_state["torch_cpu_rng_state"]
        if not isinstance(cpu_rng, torch.Tensor) or cpu_rng.device.type != "cpu" or cpu_rng.dtype != torch.uint8 or cpu_rng.shape != torch.get_rng_state().shape:
            raise ValueError("Saved Torch CPU RNG schema changed")
        model.coupling.load_state_dict(resume_state["coupling_weights"])
        if _coupling_hash(model) != resume_state["coupling_state_sha256"] or _coupling_hash(model) != curves[-1]["coupling_state_sha256"]:
            raise ValueError("Saved coupling hash differs from the last committed curve")
        optimizer.load_state_dict(copy.deepcopy(resume_state["optimizer_state_dict"]))
        random.bit_generator.state = copy.deepcopy(resume_state["numpy_rng_state"])
        torch.set_rng_state(cpu_rng.clone())  # Restore only after model/optimizer reconstruction.
        model.epochs = completed_epoch

    def emit(epoch, losses):
        model.epochs = epoch
        prediction = model.predict(qx, qparent)
        with torch.no_grad():
            change = model.coupling(state)
            predicted = expert_physical(log_value, change)
            current_loss = risk_loss(risk, log_value, change, truth, model.loss_scale,
                                     parent_time=parent_time, lower=model.lower, upper=model.upper)
            if parent_time is not None:
                output, before_clip = composed_time(parent_time, log_value, change, model.lower, model.upper)
                composition_mae = float(abs(output.numpy() - y[:, 1]).mean())
                floor = float((before_clip < model.lower).double().mean())
                ceiling = float((before_clip > model.upper).double().mean())
            else:
                composition_mae = floor = ceiling = None
        row = {"epoch": epoch, "risk": risk,
               "training_risk_objective": float(np.mean(losses)) if losses else float(current_loss),
               "training_risk_at_checkpoint": float(current_loss),
               "training_expert_physical_mae": float(abs(predicted.numpy() - y[:, 1]).mean()),
               "train_composition_oof_parent_mae": composition_mae,
               "final_floor_fraction": floor, "final_ceiling_fraction": ceiling,
               "final_clip_fraction": floor + ceiling if floor is not None else None,
               "exp_log_floor_fraction": float(((log_value + change) < -25).float().mean()),
               "exp_log_ceiling_fraction": float(((log_value + change) > 25).float().mean()),
               "gradient_norm_before_clip_mean": float(np.mean(gradient_norms)) if gradient_norms else None,
               "gradient_norm_before_clip_max": float(max(gradient_norms)) if gradient_norms else None,
               "gradient_clip_fraction": float(np.mean(clip_events)) if clip_events else None,
               "optimizer_steps_at_checkpoint": optimizer_steps,
               "warm_fit_scope": "current supplied FIT only; original warm is in-sample own-FIT",
               "original_expert_parameters_frozen": True,
               "parent_constants_without_optimizer_gradients": True,
               "checkpoint_predictions_without_query_targets": True,
               "continuous_optimizer_and_RNG": True,
               "immutable_reference_sha256": reference_hash,
               "coupling_state_sha256": _coupling_hash(model)}
        row["optimizer_state_sha256"] = _training_value_hash(optimizer.state_dict())
        row["numpy_rng_state_sha256"] = _training_value_hash(random.bit_generator.state)
        row["torch_cpu_rng_state_sha256"] = _training_value_hash(torch.get_rng_state())
        curves.append(row)
        checkpoint_epochs.append(epoch)
        if checkpoint_callback is not None:
            cpu_rng = torch.get_rng_state().clone()
            try:
                checkpoint_callback(model, prediction.copy(), copy.deepcopy(row), capture(epoch))
            finally:
                torch.set_rng_state(cpu_rng)  # Archive/replay work cannot alter training RNG.
            if _coupling_hash(model) != row["coupling_state_sha256"] or model.epochs != epoch or model.config != config:
                raise ValueError("Checkpoint callback changed the continuous training state")
        if _reference_hash(model, state, log_value) != reference_hash or any(p.requires_grad or p.grad is not None for p in model.original.parameters()):
            raise ValueError("Warm/reference/normalization changed at a checkpoint")
        gradient_norms.clear()
        clip_events.clear()
        return prediction

    prediction = model.predict(qx, qparent) if resume_state is not None else emit(0, [])
    for epoch in range(completed_epoch + 1, fixed_epochs + 1):
        model.coupling.train()
        losses = []
        for batch in np.array_split(random.permutation(len(x)), max(1, int(np.ceil(len(x) / 256)))):
            change = model.coupling(state[batch])
            loss = risk_loss(risk, log_value[batch], change, truth[batch], model.loss_scale,
                             parent_time=parent_time[batch] if parent_time is not None else None,
                             lower=model.lower, upper=model.upper)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite C063 risk")
            optimizer.zero_grad()
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.coupling.parameters(), 2.)
            optimizer.step()
            optimizer_steps += 1
            losses.append(float(loss.detach()))
            gradient_norms.append(float(norm))
            clip_events.append(float(norm) > 2.)
        if phase == "engineering_two_epoch" or epoch % 10 == 0 or epoch == fixed_epochs:
            prediction = emit(epoch, losses)
    return {"model": model, "prediction": prediction,
            "train_prediction": model.predict(x, fit_parent) if fit_parent is not None else None,
            "curves": curves, "checkpoint_epochs": checkpoint_epochs,
            "completed_epochs": fixed_epochs, "optimizer_steps": optimizer_steps,
            "risk": risk, "member_coefficient_exact": MEMBER_COEFFICIENT_EXACT,
            "parent_binding": binding, "immutable_reference_sha256": reference_hash,
            "coupling_initialization_sha256": initialization_hash,
            "original_source_sha256": ORIGINAL_SOURCE_SHA256,
            "query_targets_accepted": False, "continuous_optimizer_and_RNG": True,
            "training_state": capture(fixed_epochs), "resumed_from_epoch": completed_epoch if resume_state is not None else None}


def fit_predict(config, x, y, fit_parent, qx, qparent, names, seed,
                selection_y=None, selected_settings=None, callback=lambda: None,
                *, phase="inner_selection", fit_parent_provenance=None):
    """DEPRECATED: historical synthetic compatibility; never call from workers.

    This retains the original API outputs. New controls also return risk/parent
    bindings and gradient/clipping diagnostics. No official or outer metric is
    accepted. All parent preparation and own-FIT warm-scope verification belong
    to the calling isolated worker and its independently checked data capsule.
    """
    config = dict(config)
    risk = _validate_config(config, seed)
    if phase not in ("inner_selection", "frozen_outer"):
        raise ValueError("Unknown head phase")
    if phase == "frozen_outer":
        if selection_y is not None or selected_settings is None:
            raise ValueError("Frozen outer requires fixed settings and forbids query/outer labels")
    elif selected_settings is not None or selection_y is None:
        raise ValueError("Only own-inner query labels may select checkpoints")
    for key in ("outer_y", "query_y", "metric_truth", "selection_y"):
        if key in config:
            raise ValueError("Query/outer labels are forbidden in config")
    x, y, qx, qparent = (np.asarray(v) for v in (x, y, qx, qparent))
    if x.ndim != 2 or qx.ndim != 2 or x.shape[1] != qx.shape[1] or len(names) != x.shape[1]:
        raise ValueError("Expected aligned FIT/query feature matrices")
    if y.shape != (len(x), 2) or qparent.shape != (len(qx), 2) or not len(x):
        raise ValueError("Expected nonempty FIT y and Nx2 query parent")
    if not all(np.isfinite(v).all() for v in (x, y, qx, qparent)) or (y[:, 1] <= 0).any():
        raise ValueError("FIT/query values must be finite and FIT Time strictly positive")
    if selection_y is not None:
        selection_y = np.asarray(selection_y)
        if selection_y.shape != qparent.shape or not np.isfinite(selection_y).all():
            raise ValueError("Own-inner selection labels have the wrong shape or values")
    binding = validate_fit_parent(fit_parent, x, fit_parent_provenance) if risk == COMPOSED_RISK else None
    if fit_parent is not None:
        fit_parent = np.asarray(fit_parent)
        if fit_parent.shape != y.shape or not np.isfinite(fit_parent).all():
            raise ValueError("Expected finite FIT-parent diagnostic matrix")
    if selected_settings is not None:
        fixed = dict(selected_settings)
        epochs = fixed.get("epochs")
        if isinstance(epochs, bool) or not isinstance(epochs, (int, np.integer)) or epochs < 0 or epochs > 120 or epochs % 10:
            raise ValueError("Frozen epoch must be an original checkpoint from 0 through 120")
        if (fixed.get("coupling"), fixed.get("readout")) != ("bilinear", "direct"):
            raise ValueError("Frozen C063 graph differs")
        if "risk" in fixed and fixed["risk"] != risk:
            raise ValueError("Frozen risk differs from the current objective")
        if "member_coefficient_exact" in fixed and fixed["member_coefficient_exact"] != MEMBER_COEFFICIENT_EXACT:
            raise ValueError("Frozen exact coefficient differs")
        if risk != ORIGINAL_RISK and (fixed.get("risk") != risk or fixed.get("member_coefficient_exact") != MEMBER_COEFFICIENT_EXACT):
            raise ValueError("Frozen risk or exact coefficient differs")
    else:
        fixed = {"epochs": 0, "coupling": "bilinear", "readout": "direct"}
        if risk != ORIGINAL_RISK:
            fixed.update(risk=risk, member_coefficient_exact=MEMBER_COEFFICIENT_EXACT)
    # Necessary tiny equality checks call the actual unchanged original function.
    # Completed actual-data original-risk jobs are never scheduled by this module.
    if risk == ORIGINAL_RISK:
        result = _original.fit_predict(config, x, y, fit_parent, qx, qparent, names, seed,
                                       selection_y=selection_y, selected_settings=selected_settings,
                                       callback=callback)
        result.update(risk=risk, original_source_sha256=ORIGINAL_SOURCE_SHA256)
        return result
    maximum = fixed["epochs"] if phase == "frozen_outer" else MAX_EPOCHS
    model = ComposedRiskHead(config, names, seed)
    curves = []
    reference_hash = None
    initialization_hash = None
    if maximum:
        callback()
        state, log_value = model.initialize(x, y)
        reference_hash = _reference_hash(model, state, log_value)
        initialization_hash = hashlib.sha256("".join(
            name + array_sha256(value.detach().numpy())
            for name, value in model.coupling.state_dict().items()).encode()).hexdigest()
        truth = torch.tensor(y[:, 1], dtype=torch.float64 if risk == COMPOSED_RISK else torch.float32)
        parent_time = torch.tensor(fit_parent[:, 1], dtype=torch.float64) if risk == COMPOSED_RISK else None
        optimizer = torch.optim.AdamW(model.coupling.parameters(), lr=.001, weight_decay=.01)
        random = np.random.default_rng(seed)
        best = float(abs(qparent[:, 1] - selection_y[:, 1]).mean()) if selection_y is not None else None
        best_state = None
        checkpoint_gradient_norms = []
        checkpoint_clip_events = []
        for epoch in range(1, maximum + 1):
            callback()
            model.coupling.train()
            losses = []
            # This is the original array_split allocation and RNG sequence.
            for batch in np.array_split(random.permutation(len(x)), max(1, int(np.ceil(len(x) / 256)))):
                change = model.coupling(state[batch])
                loss = risk_loss(risk, log_value[batch], change, truth[batch], model.loss_scale,
                                 parent_time=parent_time[batch] if parent_time is not None else None,
                                 lower=model.lower, upper=model.upper)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite C063 risk")
                optimizer.zero_grad()
                loss.backward()
                norm = nn.utils.clip_grad_norm_(model.coupling.parameters(), 2.)
                optimizer.step()
                losses.append(float(loss.detach()))
                checkpoint_gradient_norms.append(float(norm))
                checkpoint_clip_events.append(float(norm) > 2.)
            model.epochs = epoch
            if epoch % 10 == 0 or epoch == maximum:
                p = model.predict(qx, qparent)
                with torch.no_grad():
                    change = model.coupling(state)
                    predicted = expert_physical(log_value, change)
                    if fit_parent is not None:
                        tp, before_clip = composed_time(torch.tensor(fit_parent[:, 1], dtype=torch.float64),
                                                        log_value, change, model.lower, model.upper)
                        composition_mae = float(abs(tp.numpy() - y[:, 1]).mean())
                        floor = float((before_clip < model.lower).double().mean())
                        ceiling = float((before_clip > model.upper).double().mean())
                    else:
                        composition_mae = floor = ceiling = None
                row = {"epoch": epoch, "risk": risk,
                       "training_risk_objective": float(np.mean(losses)),
                       "training_expert_physical_mae": float(abs(predicted.numpy() - y[:, 1]).mean()),
                       "train_composition_oof_parent_mae": composition_mae,
                       "final_floor_fraction": floor, "final_ceiling_fraction": ceiling,
                       "final_clip_fraction": floor + ceiling if floor is not None else None,
                       "exp_log_floor_fraction": float(((log_value + change) < -25).float().mean()),
                       "exp_log_ceiling_fraction": float(((log_value + change) > 25).float().mean()),
                       "gradient_norm_before_clip_mean": float(np.mean(checkpoint_gradient_norms)),
                       "gradient_norm_before_clip_max": float(max(checkpoint_gradient_norms)),
                       "gradient_clip_fraction": float(np.mean(checkpoint_clip_events)),
                       "optimizer_steps_at_checkpoint": epoch * int(np.ceil(len(x) / 256)),
                       "warm_fit_scope": "current supplied FIT only; original warm is in-sample own-FIT",
                       "original_expert_parameters_frozen": True,
                       "parent_constants_without_optimizer_gradients": True}
                checkpoint_gradient_norms.clear()
                checkpoint_clip_events.clear()
                if selection_y is not None:
                    value = float(abs(p[:, 1] - selection_y[:, 1]).mean())
                    row["internal_selection_composition_time_mae"] = value
                    if value < best:
                        best = value
                        fixed["epochs"] = epoch
                        best_state = copy.deepcopy(model.coupling.state_dict())
                curves.append(row)
        if _reference_hash(model, state, log_value) != reference_hash:
            raise ValueError("Frozen warm/reference/normalization changed during optimization")
        if any(p.requires_grad or p.grad is not None for p in model.original.parameters()):
            raise ValueError("Original warm expert received optimizer gradients")
        model.epochs = fixed["epochs"]
        if selection_y is not None and best_state is not None:
            model.coupling.load_state_dict(best_state)
    return {"model": model, "prediction": model.predict(qx, qparent),
            "train_prediction": model.predict(x, fit_parent) if fit_parent is not None else None,
            "selected_settings": fixed, "selected_iterations": fixed["epochs"], "curves": curves,
            "risk": risk, "original_source_sha256": ORIGINAL_SOURCE_SHA256,
            "member_coefficient_exact": MEMBER_COEFFICIENT_EXACT,
            "parent_binding": binding, "immutable_reference_sha256": reference_hash,
            "coupling_initialization_sha256": initialization_hash}
