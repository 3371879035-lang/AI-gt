"""Necessary synthetic numerical checks only: zero research/model/optimizer updates."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from sam_primitives_v1 import Block, sam_deltas, stable_norm, temporary_sam_perturbation, check_gradient_presence


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rejects(call):
    try:
        call()
    except ValueError:
        return True
    return False


def physical_risk(theta, x, target, units):
    # Entirely synthetic positive-target problem, away from MAE kinks.
    prediction = np.exp(x @ theta)
    loss = float(np.mean(np.abs(prediction - target) / units))
    gradient = x.T @ ((np.sign(prediction-target) * prediction / units) / target.size)
    return loss, gradient


def central_gradient(function, theta, eps=1e-6):
    result = np.empty_like(theta)
    for i in range(theta.size):
        direction = np.zeros_like(theta)
        direction[i] = eps
        result[i] = (function(theta+direction)-function(theta-direction))/(2*eps)
    return result


def run():
    checks = {}
    p1 = np.array([1.0, -0.0, -3.0], dtype=np.float64)
    p2 = np.array([[0.0, -0.0], [1e10, -1e-10]], dtype=np.float64)
    p3 = np.array([7.0], dtype=np.float64)
    gs = [np.array([3.0, 4.0, 0.0], dtype=np.float64), np.zeros_like(p2), None]
    blocks = [Block('active', p1, gs[0]), Block('active_zero', p2, gs[1]), Block('unused', p3, None)]
    original = [b.parameter.tobytes() for b in blocks]
    delta, d = sam_deltas(blocks, .05)
    assert d['global_raw_gradient_norm'] == 5.0
    assert abs(d['perturbation_norm']-.05) < 1e-15
    assert abs(float(np.dot(gs[0], delta[0]))-.05*5.0) < 1e-15
    checks['global_ball_radius_and_linear_maximizer'] = dict(passed=True, radius_error=abs(d['perturbation_norm']-.05))
    assert delta[1] is not None and np.array_equal(delta[1], np.zeros_like(p2)) and delta[2] is None
    assert d['active_names'] == ['active', 'active_zero'] and d['inactive_names'] == ['unused']
    checks['zero_grad_is_active_unused_grad_remains_None'] = dict(passed=True)

    with temporary_sam_perturbation(blocks, .05):
        assert p1.tobytes() != original[0]
        assert p2.tobytes() == original[1] and p3.tobytes() == original[2]
    assert [b.parameter.tobytes() for b in blocks] == original
    checks['restore_original_bytes_not_subtract_delta'] = dict(passed=True)
    try:
        with temporary_sam_perturbation(blocks, .05):
            raise RuntimeError('synthetic second-pass failure')
    except RuntimeError as error:
        assert str(error) == 'synthetic second-pass failure'
    assert [b.parameter.tobytes() for b in blocks] == original
    checks['exception_restores_every_block_exact'] = dict(passed=True)

    a = np.array([1.0, 2.0], dtype=np.float64)
    b = np.array([3.0, 4.0], dtype=np.float64)
    g1 = np.array([1.0, 0.0], dtype=np.float64)
    g2 = np.array([0.0, 2.0], dtype=np.float64)
    delta, _ = sam_deltas([Block('a', a, g1), Block('b', b, g2)], .05)
    independent = [.05*g1/np.linalg.norm(g1), .05*g2/np.linalg.norm(g2)]
    assert abs(stable_norm(delta)-.05) < 1e-15 and abs(stable_norm(independent)-.05*np.sqrt(2)) < 1e-15
    checks['global_norm_is_not_per_layer_radius'] = dict(passed=True)

    bad_g = gs[0].copy()
    bad_g[0] = np.nan
    assert rejects(lambda: sam_deltas([Block('bad', p1, bad_g)], .05))
    assert rejects(lambda: sam_deltas(blocks, float('inf')))
    assert rejects(lambda: sam_deltas(blocks, -.1))
    assert [block.parameter.tobytes() for block in blocks] == original
    checks['nonfinite_and_invalid_radius_reject_before_mutation'] = dict(passed=True)
    assert rejects(lambda: sam_deltas([Block('a', a, g1), Block('alias', a[:1], g1[:1])], .05))
    assert rejects(lambda: sam_deltas([Block('fp32', a.astype(np.float32), g1)], .05))
    checks['alias_and_wrong_dtype_fail_closed'] = dict(passed=True)

    tiny = np.array([3e-300, 4e-300], dtype=np.float64)
    tiny_d, tiny_diag = sam_deltas([Block('tiny', a, tiny)], .05)
    assert tiny_diag['global_raw_gradient_norm'] > 0 and abs(stable_norm(tiny_d)-.05) < 1e-15
    checks['tiny_nonzero_gradient_does_not_underflow_to_inactive'] = dict(passed=True)
    smallest = float(np.nextafter(0., 1.))
    subnormal = np.array([smallest, smallest], dtype=np.float64)
    subnormal_d, subnormal_diag = sam_deltas([Block('subnormal', a, subnormal)], .05)
    expected = np.full(2, .05/np.sqrt(2), dtype=np.float64)
    subnormal_error = float(np.max(np.abs(subnormal_d[0]-expected)))
    assert subnormal_error < 1e-16 and abs(stable_norm(subnormal_d)-.05) < 1e-15
    assert subnormal_diag['active_names'] == ['subnormal']
    checks['smallest_subnormal_direction_and_radius'] = dict(passed=True, max_abs_error=subnormal_error)
    zeros = [Block('zero', a, np.zeros_like(a))]
    zero_d, zero_diag = sam_deltas(zeros, .05)
    assert zero_diag['global_raw_gradient_norm'] == 0 and np.array_equal(zero_d[0], np.zeros_like(a))
    assert zero_diag['active_names'] == ['zero']
    checks['all_zero_gradient_has_zero_perturbation_and_present_mask'] = dict(passed=True)

    theta = np.array([.13, -.17], dtype=np.float64)
    x = np.array([[1.0, -.5], [.4, 1.2], [-.7, .3]], dtype=np.float64)
    target = np.array([.4, 2.4, .3], dtype=np.float64)
    units = np.array([1.1, .8, 1.2], dtype=np.float64)
    loss, gradient = physical_risk(theta, x, target, units)
    fd = central_gradient(lambda t: physical_risk(t, x, target, units)[0], theta)
    error = float(np.max(np.abs(fd-gradient)))
    assert error < 1e-9
    checks['physical_exp_MAE_synthetic_gradient_finite_difference'] = dict(passed=True, max_abs_error=error)
    synthetic_blocks = [Block('theta', theta, gradient)]
    before = theta.tobytes()
    with temporary_sam_perturbation(synthetic_blocks, 0.0):
        loss0, gradient0 = physical_risk(theta, x, target, units)
        assert loss0 == loss and gradient0.tobytes() == gradient.tobytes() and theta.tobytes() == before
    assert theta.tobytes() == before
    checks['rho_zero_second_pass_equals_ordinary_objective_gradient'] = dict(passed=True)

    delta, _ = sam_deltas(synthetic_blocks, .05)
    detached_delta = delta[0].copy()
    with temporary_sam_perturbation(synthetic_blocks, .05):
        _, second = physical_risk(theta, x, target, units)
    detached_fd = central_gradient(lambda t: physical_risk(t+detached_delta, x, target, units)[0], theta)
    second_error = float(np.max(np.abs(second-detached_fd)))
    assert second_error < 1e-9 and theta.tobytes() == before
    checks['second_gradient_at_fixed_detached_perturbation'] = dict(passed=True, max_abs_error=second_error)
    check_gradient_presence(blocks, [gs[0].copy(), gs[1].copy(), None])
    assert rejects(lambda: check_gradient_presence(blocks, [gs[0], gs[1], np.zeros_like(p3)]))
    assert rejects(lambda: check_gradient_presence(blocks, [gs[0], None, None]))
    assert rejects(lambda: check_gradient_presence(blocks, [gs[0].tolist(), gs[1], None]))
    checks['second_mask_changed_or_unused_zero_fill_rejected'] = dict(passed=True)
    return checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default=str(Path(__file__).with_name('SAM_PRIMITIVE_CHECKS.json')))
    args = parser.parse_args()
    output = Path(args.output).resolve()
    allowed = Path(__file__).resolve().parent
    if output.parent != allowed or output.exists():
        raise ValueError('Receipt must be new and inside this independent proposal folder')
    started = datetime.now(timezone.utc).isoformat()
    checks = run()
    receipt = dict(schema='synthetic_SAM_primitives_v1', started_at_utc=started,
                   completed_at_utc=datetime.now(timezone.utc).isoformat(),
                   own_pid=os.getpid(), executable=sys.executable, argv=sys.argv,
                   source_sha256={p.name: sha(p) for p in [Path(__file__), allowed/'sam_primitives_v1.py']},
                   numpy_version=np.__version__, dtype='float64', CPU_only=True,
                   checks=checks, check_count=len(checks), passed=all(v['passed'] for v in checks.values()),
                   research_model_updates=0, optimizer_steps=0, real_data_read=False,
                   model_weights_read=False, GPU_used=False, full_Torch_integration_implemented=False,
                   limitations=['Synthetic geometry/restore checks only; no research trajectory or score.',
                                'No actual optimizer/RNG continuation, saved decoder or packet isolation was exercised.'])
    output.write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps(dict(passed=receipt['passed'], check_count=len(checks), output=str(output),
                          output_sha256=sha(output), research_model_updates=0), ensure_ascii=False))


if __name__ == '__main__':
    main()
