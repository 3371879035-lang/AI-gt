"""Explicitly invoked actual-three-fold FP64 isolation/migration/resume checks.

Writing/importing this module runs no training. Execution requires an approved
mathematical gate and three sanitized worker packets. Short updates are only
engineering contracts; they do not count as launched research chains or scores.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from engine import (ARMS, CONFIG, FreshTraining, configure, sha, write, tree_hash,
                    tensor_hash, validate_packet, cpu_tree)

SOURCE_NAMES = ('contracts.py', 'engine.py', 'model.py', 'primitive.py', 'worker.py')


def tree_equal(left, right) -> bool:
    if torch.is_tensor(left):
        return torch.is_tensor(right) and left.dtype == right.dtype \
            and left.shape == right.shape and torch.equal(left, right)
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() \
            and all(tree_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)):
        return type(left) is type(right) and len(left) == len(right) \
            and all(tree_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, np.ndarray):
        return isinstance(right, np.ndarray) and np.array_equal(left, right)
    return left == right


def training_only_state(engine: FreshTraining) -> dict:
    state = engine.state()
    return {key: state[key] for key in ('model', 'optimizer', 'rows_rng',
                                       'torch_cpu_rng', 'torch_cuda_rng', 'steps', 'trace',
                                       'module_training_modes')}


def check_one(packet: dict, arm: str, seed: int, device: str, hashes: dict,
              out: Path, *, bench_updates: int) -> dict:
    """One real FIT packet/arm, with no access to any query target source."""
    started = time.monotonic()
    original_packet = tree_hash(packet)
    cpu = FreshTraining(packet, arm, seed=seed, device='cpu', source_hashes=hashes)
    cpu_initial_hash = tensor_hash(cpu.net.state_dict())
    model = FreshTraining(packet, arm, seed=seed, device=device, source_hashes=hashes)
    if cpu_initial_hash != tensor_hash(model.net.state_dict()):
        raise AssertionError('CPU/device initialization is not exact')
    if any(parameter.dtype != torch.float64 for parameter in model.net.parameters()):
        raise AssertionError('Non-FP64 allocated parameter')
    qx = packet['query_x22'][:7]
    first = model.predict_z(qx)
    single = model.predict_z(qx[:1])
    reordered = model.predict_z(qx.flip(0)).flip(0)
    if not torch.allclose(first[:1], single, atol=1e-9, rtol=1e-9) \
            or not torch.allclose(first, reordered, atol=1e-9, rtol=1e-9):
        raise AssertionError('Query row grouping/permutation changed prediction')
    record = dict(initial_parameter_sha256=cpu_initial_hash,
                  allocated_parameters=sum(p.numel() for p in model.net.parameters()),
                  dtype='torch.float64', query_singleton_max_error=float((first[:1]-single).abs().max()),
                  query_permutation_max_error=float((first-reordered).abs().max()))
    malformed = copy.deepcopy(packet)
    malformed['query_y'] = torch.zeros((len(packet['query_ids']), 2), dtype=torch.float64)
    try:
        validate_packet(malformed)
    except ValueError:
        record['query_truth_schema_rejected'] = True
    else:
        raise AssertionError('A worker packet with query labels was accepted')
    # CPU/device tolerances are numerical migration gates, not solver repairs.
    cpu.update()
    model.update()
    lc, lg = cpu.trace[-1]['FIT_loss'], model.trace[-1]['FIT_loss']
    cg = torch.cat([p.grad.flatten() for p in cpu.net.parameters() if p.grad is not None])
    gg = torch.cat([p.grad.detach().cpu().flatten() for p in model.net.parameters() if p.grad is not None])
    relative = float((cg-gg).norm()/cg.norm().clamp_min(1e-14))
    if abs(lc-lg) > 1e-9 + 1e-8*abs(lc) or relative > 1e-7:
        raise AssertionError('CPU/device FP64 objective or gradient migration failed')
    record.update(CPU_device_FIT_loss_error=abs(lc-lg), CPU_device_gradient_relative_error=relative,
                  CPU_device_byteexact_trajectory_claimed=False)
    # Query contents cannot influence a minibatch or a single optimization step.
    changed = copy.deepcopy(packet)
    changed['query_x22'][:, :21] += 3.
    untouched = FreshTraining(packet, arm, seed=seed, device=device, source_hashes=hashes)
    untouched.update()
    untouched_state = training_only_state(untouched)
    alternative = FreshTraining(changed, arm, seed=seed, device=device, source_hashes=hashes)
    alternative.update()
    if not tree_equal(untouched_state, training_only_state(alternative)):
        raise AssertionError('Query features influenced FIT sampling or optimization')
    record['query_feature_changes_leave_training_state_exact'] = True
    # Real model, optimizer moments, row sampler, CPU RNG and selected CUDA RNG.
    full = FreshTraining(packet, arm, seed=seed, device=device, source_hashes=hashes)
    for _ in range(4):
        full.update()
    expected = full.state()
    split = FreshTraining(packet, arm, seed=seed, device=device, source_hashes=hashes)
    for _ in range(2):
        split.update()
    resume_path = out/f'{packet["scope"]}_{arm}_resume.pt'
    split.save(resume_path)
    saved = torch.load(resume_path, map_location='cpu', weights_only=True)
    rest = FreshTraining(packet, arm, seed=seed, device=device, resume=saved, source_hashes=hashes)
    if not tree_equal(saved, rest.state()):
        raise AssertionError('Zero-update restored complete state is not exact')
    for _ in range(2):
        rest.update()
    actual = rest.state()
    if not tree_equal(expected, actual):
        write(out/f'{packet["scope"]}_{arm}_RESUME_FAILURE.json',
              dict(uninterrupted_state_sha256=tree_hash(expected),
                   resumed_state_sha256=tree_hash(actual), fail_closed=True))
        raise AssertionError('Full-state four updates != two-save-restore-two')
    before_eval = tree_hash(rest.state())
    prediction = rest.predict_z(qx)
    fit_prediction = rest.predict_z(packet['fit_x22'][:4])
    if tree_hash(rest.state()) != before_eval:
        raise AssertionError('Inference consumed or changed complete training state')
    infer_path = out/f'{packet["scope"]}_{arm}_saved.pt'
    rest.save(infer_path)
    loaded = FreshTraining(packet, arm, seed=seed, device=device,
                          resume=torch.load(infer_path, map_location='cpu', weights_only=True),
                          source_hashes=hashes)
    if not torch.equal(prediction, loaded.predict_z(qx)):
        raise AssertionError('Same-device saved inference did not replay exactly')
    # Check the target geometry of this actual conditioned model after updates.
    from primitive import target_derivatives, solve_argmin
    x = packet['fit_x22'][:2].to(model.device)
    root = solve_argmin(rest.net.energy, x, config=rest.net.solver_config)
    _, _, hessian = target_derivatives(rest.net.energy, x, root.z)
    eig = torch.linalg.eigvalsh(.5*(hessian+hessian.transpose(1, 2)))
    if float(eig.min()) < 1.-rest.net.solver_config.hessian_tolerance:
        raise AssertionError('Actual FIT-conditioned strong-convexity gate failed')
    record.update(zero_update_complete_restore_exact=True, same_device_split_resume_exact=True,
                  same_device_saved_inference_exact=True,
                  resumed_complete_state_sha256=tree_hash(actual),
                  actual_target_hessian_minimum=float(eig.min()),
                  actual_target_stationarity=float(root.gradient_inf.max()),
                  solver_tolerances_changed=False, finite_fit_predictions=bool(torch.isfinite(fit_prediction).all()))
    # Optional short throughput measurement uses exactly the same math/recipe.
    if bench_updates:
        timer = FreshTraining(packet, arm, seed=seed, device=device, source_hashes=hashes)
        if model.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(model.device)
            torch.cuda.synchronize(model.device)
        begin = time.monotonic()
        for _ in range(bench_updates):
            timer.update()
        if model.device.type == 'cuda':
            torch.cuda.synchronize(model.device)
        elapsed = time.monotonic()-begin
        record.update(benchmark_updates=bench_updates, actual_update_seconds=elapsed,
                      actual_updates_per_second=bench_updates/elapsed,
                      peak_GPU_allocated_MiB=torch.cuda.max_memory_allocated(model.device)/1024**2
                                              if model.device.type == 'cuda' else None)
    if tree_hash(packet) != original_packet:
        raise AssertionError('Immutable input packet changed during the contracts')
    record.update(query_truth_physically_absent=True, original_packet_unchanged=True,
                  engineering_test_updates_per_independent_resume_trajectory=4,
                  elapsed_seconds=time.monotonic()-started, passed=True)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description='Run approved short actual-FIT contracts explicitly')
    parser.add_argument('--packet', required=True, action='append', help='Repeat once for each of 3 folds')
    parser.add_argument('--output', required=True, help='New engineering-contract output directory')
    parser.add_argument('--device', default='cuda', choices=('cpu', 'cuda'))
    parser.add_argument('--math-gate', required=True)
    parser.add_argument('--math-gate-sha256', required=True)
    parser.add_argument('--threads', default=2, type=int)
    parser.add_argument('--seed-base', default=263003, type=int)
    parser.add_argument('--bench-updates', default=0, type=int)
    args = parser.parse_args()
    if len(args.packet) != 3 or not 0 <= args.bench_updates <= 32:
        raise ValueError('Exactly 3 legal FIT folds; benchmark updates within 0..32')
    if sha(args.math_gate) != args.math_gate_sha256:
        raise ValueError('The approved mathematical gate hash changed')
    gate = json.loads(Path(args.math_gate).read_text(encoding='utf-8-sig'))
    if gate.get('passed') is not True:
        raise ValueError('Mathematical approval must pass before any real-FIT engineering update')
    configure(args.threads)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('The actual CUDA contract cannot be replaced by a CPU-only report')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'CONTRACTS.json').exists() or (out/'FAILED.json').exists():
        raise RuntimeError('Recorded contracts cannot be silently repeated')
    hashes = {name: sha(Path(__file__).parent/name) for name in SOURCE_NAMES}
    packet_list = []
    for path in args.packet:
        packet = torch.load(path, map_location='cpu', weights_only=True)
        packet['_input_sha256'] = sha(path)
        validate_packet(packet)
        packet_list.append(packet)
    if {p['scope'] for p in packet_list} != {'repeat_f0_inner', 'repeat_f1_inner', 'repeat_f2_inner'}:
        raise ValueError('Contracts must cover each distinct actual inner fold exactly once')
    records = {}
    started = time.monotonic()
    try:
        for packet in sorted(packet_list, key=lambda p: p['scope']):
            fold = int(packet['scope'].split('_')[1][1:])
            seed = args.seed_base + fold
            records[packet['scope']] = {}
            for arm in ARMS:
                record = check_one(packet, arm, seed, args.device, hashes, out,
                                   bench_updates=args.bench_updates)
                records[packet['scope']][arm] = record
                write(out/'PROGRESS.json', dict(completed=records, device=args.device,
                                               elapsed_seconds=time.monotonic()-started))
                print(json.dumps(dict(scope=packet['scope'], arm=arm, passed=True,
                                      actual_updates_per_second=record.get('actual_updates_per_second')),
                                 allow_nan=False), flush=True)
            initial = {r['initial_parameter_sha256'] for r in records[packet['scope']].values()}
            allocations = {r['allocated_parameters'] for r in records[packet['scope']].values()}
            if len(initial) != 1 or len(allocations) != 1:
                raise AssertionError('The three arms differ in initial allocation or weights')
        if any(sha(Path(__file__).parent/name) != expected for name, expected in hashes.items()):
            raise AssertionError('Source bytes changed during engineering contracts')
        report = dict(passed=True, device=args.device, all_three_actual_folds=True,
                      all_nine_contracts_passed=True, source_hashes=hashes,
                      packet_sha256s=[p['_input_sha256'] for p in packet_list],
                      math_gate_sha256=args.math_gate_sha256, config=CONFIG,
                      seed_base=args.seed_base, torch_num_threads=torch.get_num_threads(),
                      checks=records, elapsed_seconds=time.monotonic()-started,
                      query_truth_physically_absent=True, query_truth_accessed=False,
                      research_chains_launched=False, engineering_training_updates_explicit=True,
                      actual_GPU_contracts=args.device == 'cuda', solver_tolerances_changed=False,
                      official_results_or_scores_used=False)
        write(out/'CONTRACTS.json', report)
    except Exception as error:
        write(out/'FAILED.json', dict(passed=False, reason=str(error),
                                      exception_type=type(error).__name__, partial_checks=records,
                                      fail_closed=True, solver_tolerances_changed=False))
        raise


if __name__ == '__main__':
    main()
