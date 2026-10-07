"""Read-only review of the parent's composition, on independent toy inputs.

Writes only this review's own engineering_artifacts. Never reads official data.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

ROOT_SOURCE = Path(r"D:\AI+钢铁\research\gpu_breakthrough_20261003\conditional_energy_v2\source")
sys.path.insert(0, str(ROOT_SOURCE))
import torch
from model import ARMS, Model
from primitive import (DEFAULT_FEATURE_NAMES, ENGINEERING_SCOPE, FrozenTransforms,
                       LabelFreePredictor, implicit_argmin_vjp, load_checkpoint,
                       save_checkpoint, solve_argmin, target_derivatives)

ARTIFACTS = Path(__file__).resolve().parent / "engineering_artifacts"
ARTIFACTS.mkdir(exist_ok=True)
torch.set_num_threads(1)
torch.backends.mha.set_fastpath_enabled(False)
torch.use_deterministic_algorithms(True)
torch.manual_seed(263701)
DTYPE = torch.float64
CHECKS = []
STARTED = time.perf_counter()
SOURCE_HASHES = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in (ROOT_SOURCE / "model.py", ROOT_SOURCE / "primitive.py")}


def execute(name, function):
    try:
        details = function()
        CHECKS.append({"name": name, "status": "PASS", "details": details})
    except Exception as error:
        CHECKS.append({"name": name, "status": "FAIL", "error": str(error),
                       "traceback": traceback.format_exc()})
    print(CHECKS[-1]["status"], name, flush=True)


def make_model(arm):
    torch.manual_seed(263702)
    model = Model(arm).eval()
    with torch.no_grad():
        model.energy.z_affine1.weight.normal_(0, 0.15)
        model.energy.z_affine2.weight.normal_(0, 0.15)
        model.energy.linear_head.weight.normal_(0, 0.08)
        model.energy.linear_head.bias.copy_(torch.tensor([0.05, -0.08], dtype=DTYPE))
    return model


torch.manual_seed(263703)
X = torch.randn(4, 22, dtype=DTYPE)
X[:, 21] = torch.tensor([0., 1., 1., 0.], dtype=DTYPE)
Y = torch.tensor([[0.35, -0.28], [-0.41, 0.25], [0.26, 0.33], [-0.24, -0.34]], dtype=DTYPE)
TM = torch.tensor([3.0, 2.0], dtype=DTYPE)
TS = torch.tensor([0.2, 0.3], dtype=DTYPE)
UNITS = TM.exp()


@contextmanager
def perturb(parameters, directions, amount):
    originals = [p.detach().clone() for p in parameters]
    with torch.no_grad():
        for p, d, original in zip(parameters, directions, originals):
            p.copy_(original + amount * d)
    try:
        yield
    finally:
        with torch.no_grad():
            for p, original in zip(parameters, originals):
                p.copy_(original)


def finite_difference(model, parameters, directions, step=1e-5):
    with perturb(parameters, directions, step):
        upper = float(model.train_loss(X, Y, TM, TS, UNITS)[0].detach())
    with perturb(parameters, directions, -step):
        lower = float(model.train_loss(X, Y, TM, TS, UNITS)[0].detach())
    return (upper - lower) / (2 * step)


def test_all_parameter_direction(arm):
    model = make_model(arm)
    model.zero_grad(set_to_none=True)
    loss, _ = model.train_loss(X, Y, TM, TS, UNITS)
    loss.backward()
    named = list(model.named_parameters())
    directions = [torch.randn_like(p) for _, p in named]
    norm = torch.sqrt(sum(d.square().sum() for d in directions))
    directions = [d / norm for d in directions]
    automatic = sum(float((p.grad * d).sum()) if p.grad is not None else 0.0
                    for (_, p), d in zip(named, directions))
    finite = finite_difference(model, [p for _, p in named], directions)
    error = abs(automatic - finite)
    assert error < 2e-8 + 2e-5 * abs(finite), (automatic, finite, error)
    return {"arm": arm, "parameter_tensors": len(named),
            "automatic": automatic, "finite_difference": finite, "error": error,
            "parameter_tensors_with_gradient": sum(p.grad is not None for _, p in named),
            "condition_gradient_l1": sum(float(p.grad.abs().sum())
                                         for p in model.energy.condition1.parameters()
                                         if p.grad is not None)}


for arm in ARMS:
    execute(f"{arm}_all_parameter_directional_FD", lambda arm=arm: test_all_parameter_direction(arm))


def test_implicit_entire_condition_and_convex_heads():
    model = make_model("picnn_implicit_mae")
    root = solve_argmin(model.energy, X)
    z_work = root.z.detach().requires_grad_(True)
    risk = model.physical_risk(z_work, Y, TM, TS, UNITS)
    cotangent = torch.autograd.grad(risk, z_work)[0]
    expected = implicit_argmin_vjp(model.energy, X, root, cotangent).parameter_gradients
    loss, _ = model.train_loss(X, Y, TM, TS, UNITS)
    loss.backward()
    errors = {}
    for name, parameter in model.energy.named_parameters():
        assert parameter.grad is not None, name
        error = float((parameter.grad - expected[name]).abs().max())
        assert error <= 1e-13, (name, error)
        errors[name] = error
    chosen = [
        "condition1.numeric_weight", "condition1.numeric_bias", "condition1.category.weight",
        "condition1.cls", "condition1.positions", "condition1.blocks.0.self_attn.in_proj_weight",
        "condition1.blocks.1.self_attn.out_proj.weight", "condition1.blocks.0.linear1.weight",
        "condition1.readout.weight", "condition2.weight", "hidden_gate.weight",
        "raw_hidden_weight", "raw_output_weight", "z_affine1.weight", "z_affine2.weight",
    ]
    parameters = dict(model.energy.named_parameters())
    fd_errors = {}
    for name in chosen:
        parameter = parameters[name]
        # Choose its largest-magnitude analytic gradient, ensuring the selected
        # entry actually checks a used path rather than an accidental zero.
        entry = int(parameter.grad.abs().flatten().argmax())
        direction = torch.zeros_like(parameter)
        direction.flatten()[entry] = 1.0
        automatic = float(parameter.grad.flatten()[entry])
        finite = finite_difference(model, [parameter], [direction])
        error = abs(automatic - finite)
        assert error < 2e-8 + 2e-5 * abs(finite), (name, automatic, finite, error)
        fd_errors[name] = {"entry": entry, "automatic": automatic,
                           "finite_difference": finite, "error": error}
    return {"all_parameter_tensor_gradients_match_explicit_VJP": True,
            "parameter_tensors": len(errors), "max_VJP_connection_error": max(errors.values()),
            "representative_FD": fd_errors,
            "minimum_distance_from_absolute_loss_kink": float((root.z - Y).abs().min()),
            "x_gradient_connection": "linear surrogate connects parameters only; raw x is frozen"}


execute("IFT_surrogate_all_parameters_and_condition_components", test_implicit_entire_condition_and_convex_heads)


def test_condition_independence_and_inference_context():
    model = make_model("picnn_implicit_mae")
    complete = model.predict_z(X)
    split = torch.cat([model.predict_z(X[i:i + 1]) for i in range(len(X))])
    order = torch.tensor([3, 1, 0, 2])
    reordered = model.predict_z(X[order])
    duplicate = model.predict_z(torch.cat((X, X)))
    error = max(float((complete - split).abs().max()),
                float((complete[order] - reordered).abs().max()),
                float((complete.repeat(2, 1) - duplicate).abs().max()))
    assert error <= 2e-10
    model.train()
    training_mode = model.predict_z(X)
    model.eval()
    with torch.no_grad():
        no_grad = model.predict_z(X)
    assert float((complete - training_mode).abs().max()) <= 2e-10
    assert float((complete - no_grad).abs().max()) <= 2e-10
    _, _, hessian = target_derivatives(model.energy, X, complete)
    assert float(torch.linalg.eigvalsh(hessian).min()) >= 1 - 2e-10
    return {"max_group_order_duplicate_error": error,
            "train_eval_equal": True, "no_grad_inference_supported": True,
            "attention_axis": "23 feature tokens within each row, never separate query rows",
            "target_hessian_minimum": float(torch.linalg.eigvalsh(hessian).min())}


execute("Transformer_row_independence_modes_and_target_Hessian", test_condition_independence_and_inference_context)


def test_custom_restore_requires_custom_constructor():
    model = make_model("picnn_gap")
    root = model.predict_z(X)
    restored = Model(model.arm)
    restored.load_state_dict(model.state_dict(), strict=True)
    restored.eval()
    assert torch.equal(root, restored.predict_z(X))
    transforms = FrozenTransforms(
        x_mean=torch.zeros(22, dtype=DTYPE), x_scale=torch.ones(22, dtype=DTYPE),
        log_target_mean=TM, log_target_scale=TS, feature_names=DEFAULT_FEATURE_NAMES,
        target_names=("toy_1", "toy_2"), scope=ENGINEERING_SCOPE)
    path = ARTIFACTS / "intentional_unsupported_Transformer_primitive_checkpoint.pt"
    save_checkpoint(LabelFreePredictor(model.energy, transforms), path,
                    metadata={"scope": "intentional incompatible-loader engineering check"})
    rejected = False
    rejection = None
    try:
        load_checkpoint(path)
    except RuntimeError as error:
        rejected = True
        rejection = str(error)
    assert rejected
    (ARTIFACTS / "unsupported_Transformer_primitive_load_rejection.json").write_text(
        json.dumps({"rejected": True, "reason": rejection}, indent=2), encoding="utf-8")
    return {"custom_Model_state_roundtrip_exact": True,
            "generic_primitive_loader_rejects_Transformer": rejected,
            "future_custom_checkpoint_must_include": ["arm", "Transformer construction", "model state",
                "numeric-feature scaler", "spout category mapping", "log target transform",
                "solver config", "units/risk weights", "feature schema", "split/training provenance"],
            "spout_contract": "last column must be raw 0/1 categories, not standardized"}


execute("custom_Model_state_and_incompatible_primitive_loader_rejection", test_custom_restore_requires_custom_constructor)


FINAL_HASHES = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (ROOT_SOURCE / "model.py", ROOT_SOURCE / "primitive.py")}
REPORT = {
    "scope": "read-only composition review; independent engineering toys; no officialFIT or research fitting",
    "source_directory": str(ROOT_SOURCE), "source_sha256_at_start": SOURCE_HASHES,
    "source_sha256_at_end": FINAL_HASHES, "source_unchanged_during_review": SOURCE_HASHES == FINAL_HASHES,
    "passed": sum(c["status"] == "PASS" for c in CHECKS),
    "failed": sum(c["status"] == "FAIL" for c in CHECKS),
    "checks": CHECKS, "seconds": time.perf_counter() - STARTED,
    "review_observations": [
        "IFT surrogate connects every named energy parameter; independent full and condition-entry FD checks cover Transformer paths.",
        "Conditional encoder is nonconvex in x but independent of z; fixed-x strong convexity remains valid.",
        "All operations in FeatureCondition are per sample; dropout is zero; no query-batch statistics are used.",
        "The absolute physical-risk objective is nondifferentiable where prediction equals target; tested points avoid that kink.",
        "Only parameter gradients are transmitted by the linear surrogate. Trainable upstream x or target transforms would need their own connection.",
        "The current same-arm Model state roundtrip is not a complete persisted research checkpoint; arm, scaler and constructor metadata must be saved.",
        "The direct arm allocates inactive energy parameters; equal allocated parameter count does not imply equal active capacity.",
        "GPU attention derivative support, deterministic execution and real-data solver throughput are not established by CPU toys.",
        "The copied primitive may precede the final per-row gap-tolerance correction; this does not alter energy or gradient formulas.",
    ],
}
(ARTIFACTS / "transformer_composition_readonly_review.json").write_text(
    json.dumps(REPORT, indent=2, allow_nan=False), encoding="utf-8")
print(json.dumps({k: REPORT[k] for k in ("passed", "failed", "source_unchanged_during_review", "seconds")}))
if REPORT["failed"] or not REPORT["source_unchanged_during_review"]:
    raise SystemExit(1)
