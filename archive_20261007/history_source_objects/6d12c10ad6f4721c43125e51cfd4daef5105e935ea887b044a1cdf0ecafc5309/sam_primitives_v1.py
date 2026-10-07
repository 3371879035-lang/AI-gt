"""CPU NumPy SAM geometry and exact restoration; no model or optimizer runner.

This numerical prerequisite is deliberately independent of the frozen research
engine. It accepts synthetic FP64 arrays only in the accompanying checks. A real
Torch integration, packet guard, complete-state resume and decoder audit remain
unimplemented. Gradient presence, including numerical zeros, defines the active
graph; an unused gradient is None and must remain None.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
from typing import Iterator, Sequence

import numpy as np


@dataclass(frozen=True)
class Block:
    name: str
    parameter: np.ndarray
    gradient: np.ndarray | None


def stable_norm(arrays: Sequence[np.ndarray]) -> float:
    """Global L2 norm, scaled to avoid premature underflow/overflow."""
    if not arrays:
        return 0.0
    scale = max(float(np.max(np.abs(a))) if a.size else 0.0 for a in arrays)
    if scale == 0.0:
        return 0.0
    squared = math.fsum(float(np.sum((a / scale) ** 2)) for a in arrays)
    result = scale * math.sqrt(squared)
    if not math.isfinite(result):
        raise ValueError('Global gradient norm is not representable as finite FP64')
    return result


def sam_deltas(blocks: Sequence[Block], rho: float) -> tuple[list[np.ndarray | None], dict]:
    """First-order Euclidean SAM; None masks are preserved, never zero-filled."""
    if not isinstance(rho, (int, float)) or isinstance(rho, bool) \
            or not math.isfinite(rho) or rho < 0:
        raise ValueError('rho must be a finite nonnegative scalar')
    if not blocks or len({b.name for b in blocks}) != len(blocks):
        raise ValueError('Named blocks must be present and unique')
    for i, b in enumerate(blocks):
        if not isinstance(b.name, str) or not b.name:
            raise ValueError('An explicit stable parameter name is required')
        p, g = b.parameter, b.gradient
        if not isinstance(p, np.ndarray) or p.dtype != np.float64 \
                or not p.flags.writeable or not np.isfinite(p).all():
            raise ValueError('Parameters must be writable finite FP64 arrays')
        if any(np.shares_memory(p, earlier.parameter) for earlier in blocks[:i]):
            raise ValueError('Aliased parameter blocks are prohibited')
        if g is not None and (not isinstance(g, np.ndarray) or g.dtype != np.float64 \
                or g.shape != p.shape or not np.isfinite(g).all()):
            raise ValueError('Present gradients must match finite FP64 parameters')
    active = [b.gradient for b in blocks if b.gradient is not None]
    if not active:
        raise ValueError('No graph-active gradients')
    norm = stable_norm(active)
    # Normalizing by the rounded norm is wrong for the smallest subnormals:
    # norm([s,s]) rounds to s although the unit direction is [1,1]/sqrt(2).
    scale = max(float(np.max(np.abs(g))) if g.size else 0.0 for g in active)
    scaled_norm = math.sqrt(math.fsum(float(np.sum((g / scale) ** 2)) for g in active)) if scale else 0.0
    deltas = [None if b.gradient is None else np.zeros_like(b.gradient)
              if scale == 0.0 or rho == 0.0 else rho * ((b.gradient / scale) / scaled_norm)
              for b in blocks]
    # Validate every candidate before any parameter mutation.
    for b, d in zip(blocks, deltas):
        if d is not None:
            with np.errstate(over='ignore', invalid='ignore'):
                candidate = b.parameter + d
            if not np.isfinite(d).all() or not np.isfinite(candidate).all():
                raise ValueError('Perturbation would produce nonfinite parameters')
    radius = stable_norm([d for d in deltas if d is not None])
    if scale and rho and not math.isclose(radius, rho, rel_tol=64*np.finfo(np.float64).eps,
                                          abs_tol=float(np.nextafter(0., 1.))):
        raise ValueError('Actual perturbation radius differs from declared rho')
    return deltas, dict(global_raw_gradient_norm=norm,
                       perturbation_norm=radius,
                       rho=float(rho), active_names=[b.name for b in blocks if b.gradient is not None],
                       inactive_names=[b.name for b in blocks if b.gradient is None])


def check_gradient_presence(blocks: Sequence[Block], second: Sequence[np.ndarray | None]) -> None:
    """Real integration must reject a changed graph rather than invent gradients."""
    if len(blocks) != len(second):
        raise ValueError('Second gradient collection has a different length')
    for b, g in zip(blocks, second):
        if (b.gradient is None) != (g is None):
            raise ValueError('First/second gradient-presence masks differ: ' + b.name)
        if g is not None and (not isinstance(g, np.ndarray) or g.dtype != np.float64 or g.shape != b.parameter.shape
                              or not np.isfinite(g).all()):
            raise ValueError('Invalid second gradient: ' + b.name)


@contextmanager
def temporary_sam_perturbation(blocks: Sequence[Block], rho: float) -> Iterator[dict]:
    """Restore saved bytes in finally; subtraction of delta is not exact restore."""
    deltas, diagnostic = sam_deltas(blocks, rho)
    original = [b.parameter.copy() for b in blocks]
    try:
        for b, d in zip(blocks, deltas):
            # rho=0 and a numerical zero gradient must not change signed-zero bits.
            if d is not None and np.any(d != 0.0):
                np.copyto(b.parameter, b.parameter + d)
        yield diagnostic
    finally:
        for b, value in zip(blocks, original):
            np.copyto(b.parameter, value)
        if any(b.parameter.tobytes() != value.tobytes() for b, value in zip(blocks, original)):
            raise RuntimeError('Exact parameter restoration failed')
