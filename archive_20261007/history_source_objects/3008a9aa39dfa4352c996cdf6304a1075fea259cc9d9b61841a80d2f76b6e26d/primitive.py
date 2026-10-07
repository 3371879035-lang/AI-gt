"""Original FP64 PICNN mathematical primitives; no data loading or training driver.

Inspired by Amos, Xu, Kolter (ICML 2017), Section 3.2, not an author-code
reproduction. The fixed prototype has 22 label-free conditions, two convex
variables, two hidden layers of width 32, and strong-convexity constant 1.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F


SOURCES = {
    "paper": "https://proceedings.mlr.press/v70/amos17b/amos17b.pdf",
    "author_repository": "https://github.com/locuslab/icnn",
    "author_picnn_source_read": (
        "https://raw.githubusercontent.com/locuslab/icnn/master/synthetic-cls/icnn.py"
    ),
}
ENGINEERING_SCOPE = "ENGINEERING_TOY_ONLY_NOT_A_RESEARCH_TRAINING_ARTIFACT"
DEFAULT_FEATURE_NAMES = tuple(f"label_free_feature_{i:02d}" for i in range(21))


class InputValidationError(ValueError):
    """Reject ambiguous, nonfinite, incorrectly shaped, or non-FP64 inputs."""


def smooth_softplus(value: Tensor) -> Tensor:
    """Exact smooth Softplus; no finite-threshold linear branch."""
    return torch.logsumexp(torch.stack((torch.zeros_like(value), value)), dim=0)


def _require_matrix(value: Tensor, width: int, name: str) -> None:
    if not isinstance(value, Tensor):
        raise InputValidationError(f"{name} must be a torch Tensor")
    if value.ndim != 2 or value.shape[1] != width or value.shape[0] == 0:
        raise InputValidationError(f"{name} must have nonempty shape [N,{width}]")
    if value.dtype != torch.float64:
        raise InputValidationError(f"{name} must use float64, got {value.dtype}")
    if not bool(torch.isfinite(value).all()):
        raise InputValidationError(f"{name} contains nonfinite entries")


@dataclass(frozen=True)
class PICNNConfig:
    x_dim: int = 22
    z_dim: int = 2
    hidden: int = 32
    hidden_layers: int = 2
    mu: float = 1.0
    positive_floor: float = 1e-8

    def __post_init__(self) -> None:
        if (self.x_dim, self.z_dim, self.hidden, self.hidden_layers, self.mu) != (
            22, 2, 32, 2, 1.0
        ):
            raise ValueError("This gate is the fixed 22/2/32/two-layer/mu=1 prototype")
        if self.positive_floor != 1e-8:
            raise ValueError("The prototype positive floor is fixed at 1e-8")


class StrongPICNN(nn.Module):
    """Scalar conditional energy, globally 1-strongly convex in z.

    u1 = tanh(C1 x), u2 = tanh(C2 u1), with unrestricted conditional weights.
    h1 = sp(B1 (z * q1(u1)) + b1(u1)).
    h2 = sp(W+ (h1 * g1+(u1)) + B2 (z * q2(u2)) + b2(u2)).
    E  = ||z||^2/2 + a(u2).z + w+.(h2 * g2+(u2)).

    B1, B2, q1, q2, biases, and a are unrestricted. W+ and w+ are
    parameterized by smooth Softplus and remain positive after any update.
    Conditional gates multiplying convex hidden values are also positive.
    No batch normalization, dropout, or cross-query aggregation is present.
    """

    def __init__(self, config: PICNNConfig | None = None) -> None:
        super().__init__()
        self.config = config or PICNNConfig()
        h = self.config.hidden
        self.condition1 = nn.Linear(22, h, dtype=torch.float64)
        self.condition2 = nn.Linear(h, h, dtype=torch.float64)
        self.bias1 = nn.Linear(h, h, dtype=torch.float64)
        self.bias2 = nn.Linear(h, h, dtype=torch.float64)
        self.z_gate1 = nn.Linear(h, 2, dtype=torch.float64)
        self.z_gate2 = nn.Linear(h, 2, dtype=torch.float64)
        self.hidden_gate = nn.Linear(h, h, dtype=torch.float64)
        self.output_gate = nn.Linear(h, h, dtype=torch.float64)
        self.z_affine1 = nn.Linear(2, h, bias=False, dtype=torch.float64)
        self.z_affine2 = nn.Linear(2, h, bias=False, dtype=torch.float64)
        self.linear_head = nn.Linear(h, 2, dtype=torch.float64)
        initial_raw = math.log(math.expm1(1.0))
        self.raw_hidden_weight = nn.Parameter(torch.full((h, h), initial_raw,
                                                         dtype=torch.float64))
        self.raw_output_weight = nn.Parameter(torch.full((h,), initial_raw,
                                                         dtype=torch.float64))
        nn.init.zeros_(self.z_affine1.weight)
        nn.init.zeros_(self.z_affine2.weight)
        nn.init.zeros_(self.linear_head.weight)
        nn.init.zeros_(self.linear_head.bias)
        # Avoid a near-zero z passthrough caused only by random gate cancellation.
        nn.init.zeros_(self.z_gate1.weight)
        nn.init.ones_(self.z_gate1.bias)
        nn.init.zeros_(self.z_gate2.weight)
        nn.init.ones_(self.z_gate2.bias)

    def positive_hidden_weight(self) -> Tensor:
        return smooth_softplus(self.raw_hidden_weight) / 32 + self.config.positive_floor

    def positive_output_weight(self) -> Tensor:
        return smooth_softplus(self.raw_output_weight) / 32 + self.config.positive_floor

    def _energy_unchecked(self, x: Tensor, z: Tensor) -> Tensor:
        u1 = torch.tanh(self.condition1(x))
        u2 = torch.tanh(self.condition2(u1))
        h1 = smooth_softplus(self.z_affine1(z * self.z_gate1(u1)) + self.bias1(u1))
        gate1 = smooth_softplus(self.hidden_gate(u1)) + self.config.positive_floor
        h2 = smooth_softplus(
            F.linear(h1 * gate1, self.positive_hidden_weight())
            + self.z_affine2(z * self.z_gate2(u2)) + self.bias2(u2)
        )
        gate2 = smooth_softplus(self.output_gate(u2)) + self.config.positive_floor
        convex_value = (h2 * gate2 * self.positive_output_weight()).sum(dim=1)
        return 0.5 * z.square().sum(dim=1) + (self.linear_head(u2) * z).sum(dim=1) + convex_value

    def energy(self, x: Tensor, z: Tensor) -> Tensor:
        _require_matrix(x, 22, "x")
        _require_matrix(z, 2, "z")
        if x.shape[0] != z.shape[0] or x.device != z.device:
            raise InputValidationError("x and z must have matching rows and devices")
        parameter = next(self.parameters())
        if parameter.dtype != torch.float64 or parameter.device != x.device:
            raise InputValidationError("model and inputs must share FP64 dtype and device")
        return self._energy_unchecked(x, z)

    forward = energy


def target_derivatives(model: StrongPICNN, x: Tensor, z: Tensor,
                       *, create_graph: bool = False) -> tuple[Tensor, Tensor, Tensor]:
    """Per-row energies, target gradients, and target Hessians; no batch mixing."""
    with torch.enable_grad():
        z_work = z.detach().requires_grad_(True)
        energy = model.energy(x, z_work)
        gradient = torch.autograd.grad(energy.sum(), z_work, create_graph=True)[0]
        hessian_rows = [torch.autograd.grad(gradient[:, k].sum(), z_work,
                                          create_graph=create_graph,
                                          retain_graph=True)[0] for k in range(2)]
        hessian = torch.stack(hessian_rows, dim=1)
    if create_graph:
        return energy, gradient, hessian
    return energy.detach(), gradient.detach(), hessian.detach()


@dataclass(frozen=True)
class SolverConfig:
    stationarity_atol: float = 1e-10
    hessian_tolerance: float = 2e-10
    max_iterations: int = 80
    max_backtracks: int = 40
    armijo_c1: float = 1e-4
    shrink: float = 0.5
    roundoff_slack_ulps: int = 8

    def __post_init__(self) -> None:
        if not (0 < self.stationarity_atol <= 1e-8):
            raise ValueError("stationarity tolerance must be positive and at most 1e-8")
        if not (0 <= self.hessian_tolerance <= 1e-8):
            raise ValueError("invalid Hessian tolerance")
        if self.max_iterations < 0 or self.max_backtracks < 1:
            raise ValueError("invalid iteration limits")
        if not (0 < self.armijo_c1 < 0.5 and 0 < self.shrink < 1):
            raise ValueError("invalid Armijo settings")
        if not (0 <= self.roundoff_slack_ulps <= 16):
            raise ValueError("roundoff allowance must be between zero and 16 ulps")


@dataclass
class SolverResult:
    z: Tensor
    energy: Tensor
    gradient_inf: Tensor
    iterations: Tensor
    backtracks: Tensor
    converged: Tensor
    minimum_hessian_eigenvalue: Tensor
    reason: str
    config: dict[str, Any]
    trace: list[dict[str, Any]] = field(default_factory=list)

    def diagnostic(self) -> dict[str, Any]:
        return {
            "z": self.z.detach().cpu().tolist(),
            "energy": self.energy.detach().cpu().tolist(),
            "gradient_inf": self.gradient_inf.detach().cpu().tolist(),
            "iterations": self.iterations.detach().cpu().tolist(),
            "backtracks": self.backtracks.detach().cpu().tolist(),
            "converged": self.converged.detach().cpu().tolist(),
            "minimum_hessian_eigenvalue": self.minimum_hessian_eigenvalue.detach().cpu().tolist(),
            "reason": self.reason,
            "config": self.config,
            "trace": self.trace,
        }


class StationarityError(RuntimeError):
    def __init__(self, result: SolverResult):
        self.result = result
        super().__init__(f"PICNN solve rejected: {result.reason}; "
                         f"max gradient infinity norm={result.gradient_inf.max().item():.3e}")


def solve_argmin(model: StrongPICNN, x: Tensor, *, initial_z: Tensor | None = None,
                 config: SolverConfig | None = None, record_trace: bool = False) -> SolverResult:
    """Batched two-dimensional FP64 Newton/Armijo, with per-row stopping.

    Failure of any row rejects the whole call by raising StationarityError.
    Its result contains rejected iterates only for diagnosis, never a prediction.
    Returned z is detached; gradients of the exact argmin need implicit_argmin_vjp.
    """
    cfg = config or SolverConfig()
    _require_matrix(x, 22, "x")
    x_fixed = x.detach()
    z = torch.zeros((x.shape[0], 2), dtype=torch.float64, device=x.device)
    if initial_z is not None:
        _require_matrix(initial_z, 2, "initial_z")
        if initial_z.shape[0] != x.shape[0] or initial_z.device != x.device:
            raise InputValidationError("initial_z must match x rows and device")
        z = initial_z.detach().clone()
    n = x.shape[0]
    iterations = torch.zeros(n, dtype=torch.int64, device=x.device)
    backtracks = torch.zeros_like(iterations)
    trace: list[dict[str, Any]] = []
    energy = torch.full((n,), float("nan"), dtype=torch.float64, device=x.device)
    grad_inf = torch.full_like(energy, float("inf"))
    min_eig = torch.full_like(energy, float("nan"))
    converged = torch.zeros(n, dtype=torch.bool, device=x.device)

    def finish(reason: str, rejected: bool) -> SolverResult:
        result = SolverResult(z.detach(), energy.detach(), grad_inf.detach(),
                              iterations.detach(), backtracks.detach(), converged.detach(),
                              min_eig.detach(), reason, asdict(cfg), trace)
        if rejected:
            raise StationarityError(result)
        return result

    for step in range(cfg.max_iterations + 1):
        energy, gradient, hessian = target_derivatives(model, x_fixed, z)
        if not bool(torch.isfinite(energy).all() and torch.isfinite(gradient).all()
                    and torch.isfinite(hessian).all()):
            return finish("nonfinite_energy_gradient_or_hessian", True)
        symmetry_error = (hessian - hessian.transpose(1, 2)).abs().amax(dim=(1, 2))
        if bool((symmetry_error > cfg.hessian_tolerance).any()):
            return finish("target_hessian_not_symmetric", True)
        hessian = 0.5 * (hessian + hessian.transpose(1, 2))
        min_eig = torch.linalg.eigvalsh(hessian)[:, 0]
        grad_inf = gradient.abs().amax(dim=1)
        converged = grad_inf <= cfg.stationarity_atol
        if bool((min_eig < 1.0 - cfg.hessian_tolerance).any()):
            return finish("strong_convexity_gate_failed", True)
        if record_trace:
            trace.append({"iteration": step, "energy": energy.cpu().tolist(),
                          "gradient_inf": grad_inf.cpu().tolist(),
                          "minimum_hessian_eigenvalue": min_eig.cpu().tolist()})
        if bool(converged.all()):
            return finish("all_rows_stationary", False)
        if step == cfg.max_iterations:
            return finish("maximum_iterations_without_stationarity", True)
        active = ~converged
        direction = torch.linalg.solve(hessian, -gradient.unsqueeze(2)).squeeze(2)
        slope = (gradient * direction).sum(dim=1)
        if not bool(torch.isfinite(direction).all()) or bool((slope[active] >= 0).any()):
            return finish("newton_direction_invalid", True)
        alpha = torch.ones(n, dtype=torch.float64, device=x.device)
        accepted = ~active
        trial_z = z.clone()
        allowance = (cfg.roundoff_slack_ulps * torch.finfo(torch.float64).eps
                     * (1.0 + energy.abs()))
        for _ in range(cfg.max_backtracks):
            pending = ~accepted
            proposal = z + alpha.unsqueeze(1) * direction
            with torch.no_grad():
                trial_energy = model._energy_unchecked(x_fixed, proposal)
            criterion = energy + cfg.armijo_c1 * alpha * slope + allowance
            now = pending & torch.isfinite(trial_energy) & (trial_energy <= criterion)
            trial_z[now] = proposal[now]
            accepted |= now
            if bool(accepted.all()):
                break
            alpha[~accepted] *= cfg.shrink
            backtracks[~accepted] += 1
        if not bool(accepted.all()):
            return finish("armijo_line_search_failed", True)
        if record_trace:
            trace[-1]["accepted_alpha"] = alpha.cpu().tolist()
        z = trial_z.detach()
        iterations[active] += 1
    raise AssertionError("unreachable")


def energy_gap(model: StrongPICNN, x: Tensor, target_z: Tensor,
               *, solver_config: SolverConfig | None = None) -> tuple[Tensor, SolverResult]:
    """Nonnegative energy gap E(x,y)-min_z E(x,z), with Danskin stop-gradient.

    This is the Fenchel-Young gap for the energy and dual argument zero. It is
    neither negative log likelihood nor a WMAPE guarantee. No labels reach solve.
    """
    result = solve_argmin(model, x, config=solver_config)
    gap = model.energy(x, target_z) - model.energy(x, result.z.detach())
    if not bool(torch.isfinite(gap).all()):
        raise InputValidationError("nonfinite energy gap")
    # Strong convexity and accepted stationarity imply nonnegativity, within
    # floating point and root error. Never clamp this objective silently.
    tolerance = 32 * torch.finfo(torch.float64).eps * (1 + result.energy.abs())
    # In two dimensions ||g||_2^2 / (2*mu) <= ||g||_infinity^2, per row.
    tolerance += result.gradient_inf.square()
    if bool((gap.detach() < -tolerance).any()):
        raise InputValidationError("energy gap below numerical nonnegativity allowance")
    return gap, result


@dataclass
class ImplicitVJP:
    x_gradient: Tensor
    parameter_gradients: dict[str, Tensor]
    root_gradient_inf: float
    adjoint_residual_inf: float


def implicit_argmin_vjp(model: StrongPICNN, x: Tensor, result: SolverResult,
                        z_cotangent: Tensor) -> ImplicitVJP:
    """VJP of the stationary prediction: dz*/dt = -H^{-1} d(E_z)/dt.

    The derivative is of the smooth exact minimizer, not of Newton iterations.
    Only an accepted stationary result is permitted, and the current model is
    rechecked so a stale solution cannot silently produce a gradient.
    """
    _require_matrix(z_cotangent, 2, "z_cotangent")
    if z_cotangent.shape != result.z.shape or z_cotangent.device != x.device:
        raise InputValidationError("cotangent must match root shape and input device")
    if result.reason != "all_rows_stationary" or not bool(result.converged.all()):
        raise InputValidationError("implicit gradient requires an accepted stationary root")
    with torch.enable_grad():
        x_work = x.detach().requires_grad_(True)
        z_work = result.z.detach().requires_grad_(True)
        energy = model.energy(x_work, z_work)
        gradient = torch.autograd.grad(energy.sum(), z_work, create_graph=True)[0]
        hessian = torch.stack([
            torch.autograd.grad(gradient[:, k].sum(), z_work,
                                create_graph=False, retain_graph=True)[0]
            for k in range(2)
        ], dim=1)
        root_error = float(gradient.detach().abs().max())
        if root_error > result.config["stationarity_atol"]:
            raise InputValidationError("the root is stale or no longer stationary")
        if not bool(torch.isfinite(hessian).all()):
            raise InputValidationError("nonfinite implicit Hessian")
        if float(torch.linalg.eigvalsh(0.5 * (hessian + hessian.transpose(1, 2))).min()) \
                < 1.0 - result.config["hessian_tolerance"]:
            raise InputValidationError("implicit Hessian violated strong convexity")
        adjoint = torch.linalg.solve(hessian.transpose(1, 2),
                                    z_cotangent.detach().unsqueeze(2)).squeeze(2)
        residual = torch.matmul(hessian.transpose(1, 2), adjoint.unsqueeze(2)).squeeze(2)
        adjoint_error = float((residual - z_cotangent.detach()).abs().max())
        named = list(model.named_parameters())
        derivatives = torch.autograd.grad(-(gradient * adjoint.detach()).sum(),
                                          (x_work, *(p for _, p in named)),
                                          allow_unused=True)
    x_gradient = derivatives[0] if derivatives[0] is not None else torch.zeros_like(x_work)
    parameter_gradients = {
        name: derivative.detach() if derivative is not None else torch.zeros_like(parameter)
        for (name, parameter), derivative in zip(named, derivatives[1:])
    }
    if not bool(torch.isfinite(x_gradient).all()) or not all(
        bool(torch.isfinite(value).all()) for value in parameter_gradients.values()
    ):
        raise InputValidationError("nonfinite implicit gradient")
    return ImplicitVJP(x_gradient.detach(), parameter_gradients, root_error, adjoint_error)


class FrozenTransforms(nn.Module):
    """Explicit inference state. The gate does not fit these buffers on any data.

    Future use requires input statistics and log-target statistics learned only
    within a permitted training partition, plus concrete feature/target names.
    Only standardized log targets are implemented; residuals need a separate,
    explicit definition and frozen parent before implementation.
    """

    def __init__(self, *, x_mean: Tensor, x_scale: Tensor, log_target_mean: Tensor,
                 log_target_scale: Tensor, feature_names: tuple[str, ...],
                 target_names: tuple[str, str], scope: str) -> None:
        super().__init__()
        for name, value, width in (("x_mean", x_mean, 22), ("x_scale", x_scale, 22),
                                   ("log_target_mean", log_target_mean, 2),
                                   ("log_target_scale", log_target_scale, 2)):
            if value.shape != (width,) or value.dtype != torch.float64 \
                    or not bool(torch.isfinite(value).all()):
                raise InputValidationError(f"{name} must be a finite FP64 vector of length {width}")
            self.register_buffer(name, value.detach().clone())
        if bool((x_scale <= 0).any() or (log_target_scale <= 0).any()):
            raise InputValidationError("all frozen scales must be strictly positive")
        if len(feature_names) != 21 or len(set(feature_names)) != 21:
            raise InputValidationError("21 distinct label-free feature names are required")
        if "spout" in feature_names or len(target_names) != 2 or len(set(target_names)) != 2:
            raise InputValidationError("invalid feature or target schema")
        if any(name in feature_names or name == "spout" for name in target_names):
            raise InputValidationError("targets cannot appear in the inference feature schema")
        if not scope:
            raise InputValidationError("explicit artifact scope is required")
        self.feature_names = tuple(feature_names)
        self.target_names = tuple(target_names)
        self.scope = scope
        self.target_mode = "standardized_log_targets"

    def conditions(self, features: Tensor, spout: Tensor) -> Tensor:
        _require_matrix(features, 21, "features")
        _require_matrix(spout, 1, "spout")
        if features.shape[0] != spout.shape[0] or features.device != spout.device:
            raise InputValidationError("features and spout must have matching rows and devices")
        x = torch.cat((features, spout), dim=1)
        if x.device != self.x_mean.device:
            raise InputValidationError("transforms and inputs must share device")
        result = (x - self.x_mean) / self.x_scale
        if not bool(torch.isfinite(result).all()):
            raise InputValidationError("nonfinite normalized conditions")
        return result

    def encode_targets(self, positive_targets: Tensor) -> Tensor:
        _require_matrix(positive_targets, 2, "positive_targets")
        if bool((positive_targets <= 0).any()):
            raise InputValidationError("log targets must be strictly positive")
        return (positive_targets.log() - self.log_target_mean) / self.log_target_scale

    def decode_targets(self, z: Tensor) -> Tensor:
        _require_matrix(z, 2, "z")
        targets = torch.exp(z * self.log_target_scale + self.log_target_mean)
        if not bool(torch.isfinite(targets).all()) or bool((targets <= 0).any()):
            raise InputValidationError("decoded log targets overflowed or underflowed")
        return targets

    def schema(self) -> dict[str, Any]:
        return {"feature_names": list(self.feature_names), "spout_name": "spout",
                "target_names": list(self.target_names), "target_mode": self.target_mode,
                "scope": self.scope}


@dataclass
class Prediction:
    standardized_log_targets: Tensor
    positive_targets: Tensor
    solver: SolverResult


class LabelFreePredictor(nn.Module):
    """Prediction API accepts 21 feature columns and spout; no labels or group IDs."""

    def __init__(self, model: StrongPICNN, transforms: FrozenTransforms,
                 solver_config: SolverConfig | None = None) -> None:
        super().__init__()
        self.model = model
        self.transforms = transforms
        self.solver_config = solver_config or SolverConfig()

    def predict(self, features: Tensor, spout: Tensor) -> Prediction:
        x = self.transforms.conditions(features, spout)
        result = solve_argmin(self.model, x, config=self.solver_config)
        targets = self.transforms.decode_targets(result.z)
        return Prediction(result.z, targets, result)

    forward = predict


def save_checkpoint(predictor: LabelFreePredictor, path: str | Path,
                    *, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    """Save every inference component plus RNG provenance; never an external weight.

    This is not a resumable research-training checkpoint: no research optimizer,
    data split, official evidence, or training protocol has been authorized here.
    """
    extra = metadata or {}
    json.dumps(extra, ensure_ascii=False, allow_nan=False)
    constitution = {
        "format": "strong_picnn_original_primitives_v1",
        "architecture": asdict(predictor.model.config),
        "solver": asdict(predictor.solver_config),
        "transforms_and_schema": predictor.transforms.schema(),
        "sources": SOURCES,
        "implementation": "original mathematical prototype, not full author implementation",
        "objective": "conditional_energy_gap_if_supervised; not NLL or WMAPE guarantee",
        "metadata": extra,
    }
    state = {name: value.detach().cpu().clone() for name, value in predictor.state_dict().items()}
    payload = {"constitution": constitution, "state_dict": state,
               "torch_rng_state": torch.get_rng_state()}
    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, target_path)
    return constitution


def load_checkpoint(path: str | Path, *, device: str = "cpu") -> tuple[LabelFreePredictor, dict[str, Any]]:
    """Restore complete inference state with a restricted torch weights-only load."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    constitution = payload["constitution"]
    if constitution["format"] != "strong_picnn_original_primitives_v1":
        raise InputValidationError("unsupported PICNN checkpoint format")
    config = PICNNConfig(**constitution["architecture"])
    solver = SolverConfig(**constitution["solver"])
    schema = constitution["transforms_and_schema"]
    if schema["target_mode"] != "standardized_log_targets" or schema["spout_name"] != "spout":
        raise InputValidationError("unsupported transform schema")
    state = payload["state_dict"]
    transforms = FrozenTransforms(
        x_mean=state["transforms.x_mean"], x_scale=state["transforms.x_scale"],
        log_target_mean=state["transforms.log_target_mean"],
        log_target_scale=state["transforms.log_target_scale"],
        feature_names=tuple(schema["feature_names"]), target_names=tuple(schema["target_names"]),
        scope=schema["scope"],
    )
    predictor = LabelFreePredictor(StrongPICNN(config), transforms, solver)
    predictor.load_state_dict(state, strict=True)
    predictor = predictor.to(device=device, dtype=torch.float64)
    predictor.eval()
    return predictor, constitution
