"""Foreground, CPU-only numerical gate on declared engineering toy tensors.

No officialFIT access, research fitting, score estimation, external weights,
background worker, optimizer sweep, or prior construction takes place.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import inspect
import json
import platform
from pathlib import Path
import sys
import time
import traceback

import torch

from picnn import (
    DEFAULT_FEATURE_NAMES, ENGINEERING_SCOPE, SOURCES,
    FrozenTransforms, InputValidationError, LabelFreePredictor,
    PICNNConfig, SolverConfig, StationarityError, StrongPICNN,
    energy_gap, implicit_argmin_vjp, load_checkpoint, save_checkpoint,
    smooth_softplus, solve_argmin, target_derivatives,
)


HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "engineering_artifacts"
ARTIFACTS.mkdir(exist_ok=True)
DTYPE = torch.float64
SEED = 20261003
torch.set_num_threads(1)
torch.manual_seed(SEED)
GENERATOR = torch.Generator().manual_seed(SEED + 1)


def random_tensor(*shape: int) -> torch.Tensor:
    return torch.randn(shape, generator=GENERATOR, dtype=DTYPE)


def make_perturbed_model() -> StrongPICNN:
    model = StrongPICNN()
    with torch.no_grad():
        model.z_affine1.weight.copy_(0.21 * random_tensor(32, 2))
        model.z_affine2.weight.copy_(0.17 * random_tensor(32, 2))
        model.linear_head.weight.copy_(0.12 * random_tensor(2, 32))
        model.linear_head.bias.copy_(torch.tensor([0.17, -0.13], dtype=DTYPE))
        model.raw_hidden_weight.add_(0.3 * random_tensor(32, 32))
        model.raw_output_weight.add_(0.3 * random_tensor(32))
        model.z_gate1.weight.copy_(0.04 * random_tensor(2, 32))
        model.z_gate2.weight.copy_(0.04 * random_tensor(2, 32))
    return model


def make_transforms() -> FrozenTransforms:
    return FrozenTransforms(
        x_mean=torch.linspace(-0.3, 0.3, 22, dtype=DTYPE),
        x_scale=torch.linspace(0.8, 1.2, 22, dtype=DTYPE),
        log_target_mean=torch.tensor([math_log(2.0), math_log(3.0)], dtype=DTYPE),
        log_target_scale=torch.tensor([0.3, 0.5], dtype=DTYPE),
        feature_names=DEFAULT_FEATURE_NAMES,
        target_names=("engineering_positive_target_1", "engineering_positive_target_2"),
        scope=ENGINEERING_SCOPE,
    )


def math_log(value: float) -> float:
    import math
    return math.log(value)


def assert_close(actual: torch.Tensor | float, expected: torch.Tensor | float,
                 *, atol: float = 2e-7, rtol: float = 2e-5) -> float:
    a = torch.as_tensor(actual, dtype=DTYPE)
    b = torch.as_tensor(expected, dtype=DTYPE)
    torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
    return float((a - b).abs().max())


@contextmanager
def displaced(parameters, directions, amount: float):
    originals = [p.detach().clone() for p in parameters]
    with torch.no_grad():
        for parameter, direction, original in zip(parameters, directions, originals):
            parameter.copy_(original + amount * direction)
    try:
        yield
    finally:
        with torch.no_grad():
            for parameter, original in zip(parameters, originals):
                parameter.copy_(original)


def full_parameter_direction(model: StrongPICNN):
    named = list(model.named_parameters())
    directions = [random_tensor(*p.shape) for _, p in named]
    length = torch.sqrt(sum(d.square().sum() for d in directions))
    directions = [d / length for d in directions]
    return named, directions


CHECKS = []
STARTED = time.perf_counter()


def check(name):
    def decorate(function):
        started = time.perf_counter()
        try:
            details = function()
            record = {"name": name, "status": "PASS", "seconds": time.perf_counter() - started,
                      "details": details}
        except Exception as error:
            record = {"name": name, "status": "FAIL", "seconds": time.perf_counter() - started,
                      "error": str(error), "traceback": traceback.format_exc()}
        CHECKS.append(record)
        print(f"{record['status']} {name}", flush=True)
        return function
    return decorate


@check("fixed_architecture_and_positive_parameterization")
def check_architecture():
    model = StrongPICNN()
    assert asdict(model.config) == asdict(PICNNConfig())
    with torch.no_grad():
        model.raw_hidden_weight.fill_(-100.0)
        model.raw_output_weight.fill_(-100.0)
    assert bool((model.positive_hidden_weight() > 0).all())
    assert bool((model.positive_output_weight() > 0).all())
    extreme = torch.tensor([-10000.0, -100.0, 0.0, 100.0, 10000.0], dtype=DTYPE,
                           requires_grad=True)
    value = smooth_softplus(extreme)
    gradient = torch.autograd.grad(value.sum(), extreme, create_graph=True)[0]
    curvature = torch.autograd.grad(gradient.sum(), extreme)[0]
    assert bool(torch.isfinite(value).all() and torch.isfinite(gradient).all()
                and torch.isfinite(curvature).all())
    assert bool((gradient >= 0).all() and (curvature >= 0).all())
    return {"parameters": sum(p.numel() for p in model.parameters()),
            "hidden_layers": 2, "hidden_width": 32, "mu": 1,
            "softplus_test_range": [-10000, 10000], "dtype": "float64"}


@check("initial_minimum_exact_zero_and_identity_hessian")
def check_initial():
    model = StrongPICNN()
    x = 3 * random_tensor(19, 22)
    root = solve_argmin(model, x, record_trace=True)
    assert torch.equal(root.z, torch.zeros_like(root.z))
    assert torch.equal(root.gradient_inf, torch.zeros_like(root.gradient_inf))
    assert torch.equal(root.iterations, torch.zeros_like(root.iterations))
    _, gradient, hessian = target_derivatives(model, x, random_tensor(19, 2))
    assert torch.equal(hessian, torch.eye(2, dtype=DTYPE).expand(19, 2, 2))
    arbitrary_z = 4 * random_tensor(19, 2)
    _, arbitrary_grad, _ = target_derivatives(model, x, arbitrary_z)
    assert torch.equal(arbitrary_grad, arbitrary_z)
    return {"rows": 19, "initial_root_max_abs": float(root.z.abs().max()),
            "gradient_inf": float(root.gradient_inf.max()), "iterations": 0,
            "identity_hessian_bit_exact": True}


@check("hessian_lower_bound_and_joint_target_curvature")
def check_hessian():
    model = make_perturbed_model()
    all_eigenvalues = []
    maximum_symmetry = 0.0
    off_diagonal = 0.0
    for xscale, zscale in ((0.1, 0.0), (1.0, 0.5), (3.0, 5.0), (30.0, 30.0)):
        x = xscale * random_tensor(23, 22)
        z = zscale * random_tensor(23, 2)
        _, gradient, hessian = target_derivatives(model, x, z)
        assert bool(torch.isfinite(gradient).all() and torch.isfinite(hessian).all())
        all_eigenvalues.append(torch.linalg.eigvalsh(hessian))
        maximum_symmetry = max(maximum_symmetry, float((hessian - hessian.transpose(1, 2)).abs().max()))
        off_diagonal = max(off_diagonal, float(hessian[:, 0, 1].abs().max()))
    eig = torch.cat(all_eigenvalues)
    assert float(eig.min()) >= 1.0 - 2e-10
    assert off_diagonal > 1e-5
    assert maximum_symmetry <= 2e-12
    return {"probes": 92, "min_eigenvalue": float(eig.min()),
            "max_eigenvalue": float(eig.max()), "max_symmetry_error": maximum_symmetry,
            "max_nonseparable_off_diagonal": off_diagonal}


@check("strict_unique_root_by_multistart_stationarity")
def check_unique_root():
    model = make_perturbed_model()
    x = 2 * random_tensor(7, 22)
    starts = [torch.zeros(7, 2, dtype=DTYPE),
              torch.full((7, 2), 15.0, dtype=DTYPE),
              torch.full((7, 2), -15.0, dtype=DTYPE),
              50 * random_tensor(7, 2)]
    results = [solve_argmin(model, x, initial_z=start, record_trace=True) for start in starts]
    error = max(float((result.z - results[0].z).abs().max()) for result in results)
    assert error <= 2e-9
    assert max(float(result.gradient_inf.max()) for result in results) <= 1e-10
    (ARTIFACTS / "multistart_solver_traces.json").write_text(
        json.dumps([result.diagnostic() for result in results], indent=2, allow_nan=False),
        encoding="utf-8")
    return {"rows": 7, "starts": 4, "max_root_disagreement": error,
            "max_gradient_inf": max(float(r.gradient_inf.max()) for r in results),
            "max_iterations": max(int(r.iterations.max()) for r in results),
            "max_backtracks": max(int(r.backtracks.max()) for r in results),
            "global_uniqueness": "proved by fixed mu=1 strong convexity; multistart is a numerical cross-check"}


@check("target_gradient_hessian_finite_difference_and_autograd")
def check_target_derivatives():
    model = make_perturbed_model()
    x = random_tensor(3, 22)
    z = 0.8 * random_tensor(3, 2)
    _, gradient, hessian = target_derivatives(model, x, z)
    step = 1e-5
    finite_gradient = torch.zeros_like(gradient)
    finite_hessian = torch.zeros_like(hessian)
    for dimension in range(2):
        direction = torch.zeros_like(z)
        direction[:, dimension] = step
        with torch.no_grad():
            finite_gradient[:, dimension] = (model.energy(x, z + direction)
                                            - model.energy(x, z - direction)) / (2 * step)
        _, upper_gradient, _ = target_derivatives(model, x, z + direction)
        _, lower_gradient, _ = target_derivatives(model, x, z - direction)
        finite_hessian[:, :, dimension] = (upper_gradient - lower_gradient) / (2 * step)
    gradient_error = assert_close(gradient, finite_gradient, atol=2e-9, rtol=1e-7)
    hessian_error = assert_close(hessian, finite_hessian, atol=2e-9, rtol=1e-7)
    z_autograd = z.detach().requires_grad_(True)
    passed = torch.autograd.gradcheck(lambda zz: model.energy(x, zz), (z_autograd,),
                                     eps=1e-6, atol=2e-6, rtol=1e-5)
    assert passed
    return {"rows": 3, "finite_difference_step": step,
            "max_gradient_error": gradient_error, "max_hessian_error": hessian_error,
            "torch_autograd_gradcheck": True}


@check("all_parameter_directional_energy_gradient")
def check_parameter_gradient():
    model = make_perturbed_model()
    x, z = random_tensor(4, 22), random_tensor(4, 2)
    named, directions = full_parameter_direction(model)
    parameters = [p for _, p in named]
    gradients = torch.autograd.grad(model.energy(x, z).mean(), parameters)
    automatic = sum((g * d).sum() for g, d in zip(gradients, directions))
    step = 1e-5
    with displaced(parameters, directions, step), torch.no_grad():
        upper = model.energy(x, z).mean().item()
    with displaced(parameters, directions, -step), torch.no_grad():
        lower = model.energy(x, z).mean().item()
    finite = (upper - lower) / (2 * step)
    error = assert_close(automatic, finite, atol=2e-9, rtol=2e-6)
    return {"parameter_tensors": len(named), "parameter_count": sum(p.numel() for p in parameters),
            "automatic_directional_derivative": float(automatic),
            "finite_difference_derivative": finite, "absolute_error": error}


@check("energy_gap_nonnegative_and_strong_convexity_bound")
def check_gap_properties():
    model = make_perturbed_model()
    x, target = random_tensor(8, 22), 0.6 * random_tensor(8, 2)
    gap, root = energy_gap(model, x, target)
    lower = 0.5 * (target - root.z).square().sum(dim=1)
    assert bool((gap >= -1e-12).all())
    assert bool((gap.detach() >= lower - 2e-10).all())
    exact_gap, _ = energy_gap(model, x, root.z)
    assert float(exact_gap.detach().abs().max()) <= 1e-13
    return {"rows": 8, "min_gap": float(gap.detach().min()),
            "minimum_margin_above_mu_squared_distance_bound": float((gap.detach() - lower).min()),
            "root_gap_max_abs": float(exact_gap.detach().abs().max()),
            "not_a_likelihood": True, "not_a_wmape_guarantee": True}


@check("danskin_gap_parameter_and_target_gradients")
def check_danskin():
    model = make_perturbed_model()
    x = random_tensor(3, 22)
    y = (0.5 * random_tensor(3, 2)).requires_grad_(True)
    gap, root = energy_gap(model, x, y)
    named, directions = full_parameter_direction(model)
    parameters = [p for _, p in named]
    gradients = torch.autograd.grad(gap.mean(), (*parameters, y))
    _, y_gradient, _ = target_derivatives(model, x, y)
    y_error = assert_close(gradients[-1], y_gradient / len(x), atol=1e-13, rtol=1e-12)
    directional = sum((g * d).sum() for g, d in zip(gradients[:-1], directions))
    step = 1e-5
    with displaced(parameters, directions, step):
        upper = float(energy_gap(model, x, y.detach())[0].detach().mean())
    with displaced(parameters, directions, -step):
        lower = float(energy_gap(model, x, y.detach())[0].detach().mean())
    fd = (upper - lower) / (2 * step)
    directional_error = assert_close(directional, fd, atol=2e-9, rtol=2e-5)
    # Check representative entries covering every conditional/convex path.
    chosen = ["z_affine1.weight", "z_affine2.weight", "linear_head.weight",
              "raw_hidden_weight", "raw_output_weight", "hidden_gate.weight",
              "output_gate.weight", "z_gate1.weight", "condition1.weight"]
    by_name = dict(named)
    by_grad = {name: gradient for (name, _), gradient in zip(named, gradients[:-1])}
    errors = {}
    for name in chosen:
        parameter = by_name[name]
        direction = torch.zeros_like(parameter)
        direction.flatten()[0] = 1.0
        with displaced([parameter], [direction], step):
            upper = float(energy_gap(model, x, y.detach())[0].detach().mean())
        with displaced([parameter], [direction], -step):
            lower = float(energy_gap(model, x, y.detach())[0].detach().mean())
        finite = (upper - lower) / (2 * step)
        errors[name] = assert_close(by_grad[name].flatten()[0], finite, atol=2e-9, rtol=5e-5)
    return {"root_gradient_inf": float(root.gradient_inf.max()),
            "target_gradient_max_error": y_error,
            "full_parameter_directional_gradient_error": directional_error,
            "representative_parameter_entry_errors": errors,
            "root_is_detached": not root.z.requires_grad}


@check("implicit_argmin_prediction_gradient_via_hessian_solve")
def check_implicit():
    model = make_perturbed_model()
    x = random_tensor(3, 22)
    root = solve_argmin(model, x)
    cotangent = random_tensor(3, 2)
    vjp = implicit_argmin_vjp(model, x, root, cotangent)
    named, directions = full_parameter_direction(model)
    parameters = [p for _, p in named]
    automatic = sum((vjp.parameter_gradients[name] * direction).sum()
                    for (name, _), direction in zip(named, directions))
    step = 1e-5
    with displaced(parameters, directions, step):
        upper = float((solve_argmin(model, x).z * cotangent).sum())
    with displaced(parameters, directions, -step):
        lower = float((solve_argmin(model, x).z * cotangent).sum())
    parameter_fd = (upper - lower) / (2 * step)
    parameter_error = assert_close(automatic, parameter_fd, atol=2e-8, rtol=2e-5)
    x_direction = random_tensor(3, 22)
    x_direction /= x_direction.norm()
    x_automatic = (vjp.x_gradient * x_direction).sum()
    x_upper = float((solve_argmin(model, x + step * x_direction).z * cotangent).sum())
    x_lower = float((solve_argmin(model, x - step * x_direction).z * cotangent).sum())
    x_error = assert_close(x_automatic, (x_upper - x_lower) / (2 * step), atol=2e-8, rtol=2e-5)
    transforms = make_transforms()
    decoded = transforms.decode_targets(root.z)
    decoded_cotangent = random_tensor(3, 2)
    z_cotangent = decoded_cotangent * decoded * transforms.log_target_scale
    decoded_vjp = implicit_argmin_vjp(model, x, root, z_cotangent)
    decoded_auto = (decoded_vjp.x_gradient * x_direction).sum()
    decoded_upper = float((transforms.decode_targets(solve_argmin(model, x + step * x_direction).z)
                           * decoded_cotangent).sum())
    decoded_lower = float((transforms.decode_targets(solve_argmin(model, x - step * x_direction).z)
                           * decoded_cotangent).sum())
    decoded_error = assert_close(decoded_auto, (decoded_upper - decoded_lower) / (2 * step),
                                 atol=2e-8, rtol=2e-5)
    return {"rows": 3, "root_gradient_inf": vjp.root_gradient_inf,
            "adjoint_linear_solve_residual_inf": vjp.adjoint_residual_inf,
            "parameter_directional_gradient_error": parameter_error,
            "x_directional_gradient_error": x_error,
            "decoded_positive_target_gradient_error": decoded_error}


@check("batch_chunk_query_order_duplicate_and_mode_invariance")
def check_batch_invariance():
    predictor = LabelFreePredictor(make_perturbed_model(), make_transforms())
    features, spout = random_tensor(13, 21), 0.2 * random_tensor(13, 1)
    complete = predictor.predict(features, spout)
    errors = {}
    for chunk_size in (1, 3, 7):
        chunks = [predictor.predict(features[i:i + chunk_size], spout[i:i + chunk_size])
                  for i in range(0, len(features), chunk_size)]
        z = torch.cat([p.standardized_log_targets for p in chunks])
        errors[f"chunk_{chunk_size}"] = assert_close(z, complete.standardized_log_targets,
                                                    atol=2e-11, rtol=1e-10)
    order = torch.tensor([12, 2, 7, 0, 11, 5, 1, 9, 4, 6, 3, 10, 8])
    reordered = predictor.predict(features[order], spout[order])
    errors["permutation"] = assert_close(reordered.standardized_log_targets,
                                         complete.standardized_log_targets[order], atol=2e-11, rtol=1e-10)
    repeated = predictor.predict(torch.cat((features, features)), torch.cat((spout, spout)))
    errors["duplicate_queries"] = assert_close(repeated.standardized_log_targets,
                                               complete.standardized_log_targets.repeat(2, 1),
                                               atol=2e-11, rtol=1e-10)
    predictor.train()
    training_mode = predictor.predict(features, spout)
    predictor.eval()
    eval_mode = predictor.predict(features, spout)
    errors["train_eval"] = assert_close(training_mode.positive_targets, eval_mode.positive_targets,
                                        atol=0.0, rtol=0.0)
    return {"rows": 13, "errors": errors, "no_query_group_state": True}


@check("complete_inference_checkpoint_roundtrip")
def check_save_load():
    predictor = LabelFreePredictor(make_perturbed_model(), make_transforms())
    features, spout = random_tensor(5, 21), random_tensor(5, 1)
    before = predictor.predict(features, spout)
    checkpoint = ARTIFACTS / "engineering_manual_parameter_state.pt"
    constitution = save_checkpoint(predictor, checkpoint, metadata={
        "weight_origin": "local random initialization plus declared manual toy perturbations",
        "data_origin": "generated engineering tensors, never official data",
        "research_training_completed": False, "seed": SEED,
    })
    restored, loaded_constitution = load_checkpoint(checkpoint)
    assert loaded_constitution == constitution
    assert set(restored.state_dict()) == set(predictor.state_dict())
    for name, value in predictor.state_dict().items():
        assert torch.equal(value, restored.state_dict()[name]), name
    after = restored.predict(features, spout)
    prediction_error = assert_close(before.positive_targets, after.positive_targets, atol=0.0, rtol=0.0)
    (ARTIFACTS / "checkpoint_constitution.json").write_text(
        json.dumps(constitution, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return {"state_tensors": len(predictor.state_dict()), "prediction_error": prediction_error,
            "weights_only_load": True, "all_inference_state_included": True,
            "checkpoint": str(checkpoint), "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}


@check("label_free_api_transform_roundtrip_and_input_rejections")
def check_label_free():
    signature = inspect.signature(LabelFreePredictor.predict)
    assert tuple(signature.parameters) == ("self", "features", "spout")
    predictor = LabelFreePredictor(StrongPICNN(), make_transforms())
    features, spout = random_tensor(4, 21), random_tensor(4, 1)
    prediction = predictor.predict(features, spout)
    assert torch.equal(prediction.standardized_log_targets, torch.zeros(4, 2, dtype=DTYPE))
    z = random_tensor(4, 2)
    roundtrip_error = assert_close(predictor.transforms.encode_targets(
        predictor.transforms.decode_targets(z)), z, atol=2e-15, rtol=2e-15)
    rejected = []
    calls = {
        "label_argument": lambda: predictor.predict(features, spout, labels=torch.zeros(4, 2)),
        "float32": lambda: predictor.predict(features.float(), spout),
        "target_sized_feature_input": lambda: predictor.predict(features[:, :2], spout),
        "nonfinite_feature": lambda: predictor.predict(features * float("nan"), spout),
        "zero_target_log": lambda: predictor.transforms.encode_targets(torch.zeros(4, 2, dtype=DTYPE)),
        "decode_overflow": lambda: predictor.transforms.decode_targets(torch.full((4, 2), 10000.0, dtype=DTYPE)),
        "decode_underflow": lambda: predictor.transforms.decode_targets(torch.full((4, 2), -10000.0, dtype=DTYPE)),
    }
    for name, call in calls.items():
        try:
            call()
        except (TypeError, InputValidationError):
            rejected.append(name)
        else:
            raise AssertionError(f"{name} was not rejected")
    return {"signature": str(signature), "roundtrip_error": roundtrip_error,
            "rejected_inputs": rejected, "inference_has_no_label_access": True}


@check("stationarity_failure_and_stale_implicit_root_fail_closed")
def check_fail_closed():
    model = make_perturbed_model()
    x = random_tensor(3, 22)
    cfg = SolverConfig(max_iterations=0)
    rejected_result = None
    try:
        solve_argmin(model, x, config=cfg, record_trace=True)
    except StationarityError as error:
        rejected_result = error.result
    assert rejected_result is not None
    assert rejected_result.reason == "maximum_iterations_without_stationarity"
    assert not bool(rejected_result.converged.all())
    (ARTIFACTS / "intentional_stationarity_failure.json").write_text(
        json.dumps(rejected_result.diagnostic(), indent=2, allow_nan=False), encoding="utf-8")
    predictor = LabelFreePredictor(model, make_transforms(), cfg)
    prediction_rejected = False
    try:
        predictor.predict(x[:, :21], x[:, 21:])
    except StationarityError:
        prediction_rejected = True
    assert prediction_rejected
    root = solve_argmin(model, x)
    with torch.no_grad():
        model.linear_head.bias.add_(torch.tensor([0.1, 0.0], dtype=DTYPE))
    stale_rejected = False
    try:
        implicit_argmin_vjp(model, x, root, torch.ones_like(root.z))
    except InputValidationError:
        stale_rejected = True
    assert stale_rejected
    return {"forced_max_iterations": 0, "failure_reason": rejected_result.reason,
            "rejected_gradient_inf": float(rejected_result.gradient_inf.max()),
            "predict_api_rejected_unsolved_rows": prediction_rejected,
            "stale_implicit_root_rejected": stale_rejected,
            "intentional_failure_preserved": str(ARTIFACTS / "intentional_stationarity_failure.json")}


@check("supervised_engineering_toy_movement_only_five_steps")
def check_toy_movement():
    model = StrongPICNN()
    # One fully declared engineering sample. It is not a dataset, scientific
    # experiment, submission score, reusable prior, or research checkpoint.
    x = torch.linspace(-0.4, 0.4, 22, dtype=DTYPE).reshape(1, 22)
    target = torch.tensor([[0.35, -0.25]], dtype=DTYPE)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.04)
    roots = [solve_argmin(model, x).z.clone()]
    gaps = []
    for _ in range(5):
        optimizer.zero_grad(set_to_none=True)
        gap, _ = energy_gap(model, x, target)
        gaps.append(float(gap.detach().mean()))
        gap.mean().backward()
        optimizer.step()
        roots.append(solve_argmin(model, x).z.clone())
    final_gap, final_root = energy_gap(model, x, target)
    initial_error = float((roots[0] - target).square().sum())
    final_error = float((roots[-1] - target).square().sum())
    assert torch.equal(roots[0], torch.zeros_like(roots[0]))
    assert final_error < initial_error
    assert float(final_gap.detach().mean()) < gaps[0]
    assert float(((roots[-1] - roots[0]) * target).sum()) > 0
    _, _, hessian = target_derivatives(model, x, final_root.z)
    assert float(torch.linalg.eigvalsh(hessian).min()) >= 1 - 2e-10
    details = {"scope": ENGINEERING_SCOPE, "samples": 1, "steps": 5,
               "optimizer": "SGD", "learning_rate": 0.04,
               "declared_x": x.tolist(), "declared_target_z": target.tolist(),
               "roots": [root.tolist() for root in roots],
               "gaps_before_steps": gaps, "final_gap": float(final_gap.detach().mean()),
               "initial_squared_error": initial_error, "final_squared_error": final_error,
               "final_gradient_inf": float(final_root.gradient_inf.max()),
               "min_hessian_eigenvalue": float(torch.linalg.eigvalsh(hessian).min()),
               "saved_as_prior": False, "research_training": False}
    (ARTIFACTS / "supervised_engineering_movement.json").write_text(
        json.dumps(details, indent=2, allow_nan=False), encoding="utf-8")
    return details


@check("armijo_backtracking_on_high_curvature_and_line_search_failure")
def check_armijo_branch():
    # A deliberately stiff yet structurally convex toy, without fitting data.
    model = StrongPICNN()
    with torch.no_grad():
        model.z_affine2.weight[:, 0] = 10.0
        model.raw_output_weight.fill_(100.0)
        model.output_gate.weight.zero_()
        model.output_gate.bias.zero_()
        model.bias2.weight.zero_()
        model.bias2.bias.zero_()
        # 32*(100/32)*Softplus(0) is the convex output multiplier.
        multiplier = float((model.positive_output_weight() * smooth_softplus(
            torch.zeros(32, dtype=DTYPE))).sum())
        model.linear_head.bias.copy_(torch.tensor([-5 * multiplier, 0.0], dtype=DTYPE))
    x = torch.zeros(2, 22, dtype=DTYPE)
    initial = torch.tensor([[-5.0, 3.0], [5.0, -3.0]], dtype=DTYPE)
    result = solve_argmin(model, x, initial_z=initial, record_trace=True)
    assert int(result.backtracks.max()) >= 1
    assert float(result.gradient_inf.max()) <= 1e-10
    rejected_result = None
    try:
        solve_argmin(model, x, initial_z=initial,
                     config=SolverConfig(max_backtracks=1), record_trace=True)
    except StationarityError as error:
        rejected_result = error.result
    assert rejected_result is not None
    assert rejected_result.reason == "armijo_line_search_failed"
    (ARTIFACTS / "armijo_stiff_toy_diagnostics.json").write_text(
        json.dumps({"accepted": result.diagnostic(),
                    "intentional_line_search_failure": rejected_result.diagnostic()},
                   indent=2, allow_nan=False), encoding="utf-8")
    return {"rows": 2, "max_backtracks": int(result.backtracks.max()),
            "max_iterations": int(result.iterations.max()),
            "max_gradient_inf": float(result.gradient_inf.max()),
            "root_minimum_hessian_eigenvalue": float(result.minimum_hessian_eigenvalue.min()),
            "forced_max_backtracks": 1, "forced_failure_reason": rejected_result.reason}


REPORT = {
    "scope": ENGINEERING_SCOPE,
    "research_state": "mathematical engineering gate only; no officialFIT read or research model trained",
    "seed": SEED,
    "runtime": {"python": sys.version, "executable": sys.executable,
                "torch": torch.__version__, "device": "cpu", "threads": torch.get_num_threads(),
                "platform": platform.platform()},
    "architecture": asdict(PICNNConfig()),
    "default_solver": asdict(SolverConfig()),
    "sources": SOURCES,
    "checks": CHECKS,
    "passed": sum(check["status"] == "PASS" for check in CHECKS),
    "failed": sum(check["status"] == "FAIL" for check in CHECKS),
    "seconds": time.perf_counter() - STARTED,
    "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in (HERE / "picnn.py", Path(__file__).resolve())},
    "limitations": [
        "These engineering tensors establish neither research performance nor organizer acceptance.",
        "No officialFIT, external datasets, pretrained weights, real folds, WMAPE, or submission was used.",
        "Only the fixed 22/2/32x2, standardized-log-target, mu=1 prototype is implemented.",
        "The inference is numerical Newton/Armijo with strict stationarity gating, not an exact symbolic solve.",
        "The energy gap is not a probabilistic NLL and supplies no WMAPE improvement guarantee.",
        "The IFT primitive is a VJP at a checked stationary root; no full research training loop was built.",
        "The original author implementation uses other activations, solvers and tasks; this is not its full reproduction.",
        "CUDA and realistic GPU throughput have not been checked in this CPU-only environment.",
        "Semantic label-free status of future feature values needs provenance; this API alone cannot prove it.",
    ],
}
(ARTIFACTS / "checks.json").write_text(
    json.dumps(REPORT, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
print(json.dumps({key: REPORT[key] for key in ("passed", "failed", "seconds")}), flush=True)
if REPORT["failed"]:
    raise SystemExit(1)
