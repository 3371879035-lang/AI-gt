"""One hash-bound fresh-training segment on the explicitly selected GPU.

The local controller owns all query scoring. This process never loads query
truth, official outcomes, old model state, or any other process's information.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import time
import traceback
from pathlib import Path

import numpy as np
import psutil
from engine import (ARMS, CONFIG, FreshTraining, configure, sha, write, tree_hash,
                    validate_packet)
import torch

CHECKPOINTS = (0, 500, 2000, 6000, 12000, 20000)
REQUIRED_SOURCES = {'engine.py', 'worker.py', 'contracts.py', 'model.py', 'primitive.py'}


def block_network() -> None:
    def blocked(*args, **kwargs):
        raise RuntimeError('Network use during a training worker is prohibited')
    socket.create_connection = blocked
    socket.getaddrinfo = blocked
    for name in ('connect', 'connect_ex', 'send', 'sendall', 'sendto', 'sendmsg'):
        if hasattr(socket.socket, name):
            setattr(socket.socket, name, blocked)


def verify_gate(path: str, expected_sha256: str) -> dict:
    if sha(path) != expected_sha256:
        raise ValueError('Gate file bytes no longer match the approved job')
    result = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if result.get('passed') is not True:
        raise ValueError('The approved mathematical/engineering gate did not pass')
    return result


def save_prediction(path: Path, prediction: np.ndarray, query_ids: list) -> None:
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, prediction=prediction,
                            query_ids=np.asarray(query_ids, dtype=str))
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description='Execute one approved immutable research segment')
    parser.add_argument('--job', required=True)
    args = parser.parse_args()
    job_path = Path(args.job)
    job = json.loads(job_path.read_text(encoding='utf-8-sig'))
    out = Path(job['out'])
    out.mkdir(parents=True, exist_ok=True)
    if (out/'RESULT.json').exists() or (out/'FAILED.json').exists():
        raise RuntimeError('An already recorded segment cannot be repeated')
    descriptor = os.open(out/'RUN.lock', os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(descriptor)
    me = psutil.Process(os.getpid())
    # Only this process is inspected, and its identity is persisted before work.
    write(out/'DRIVER.json', dict(pid=me.pid, created=me.create_time(), exe=me.exe(),
                                  cmdline=me.cmdline(), job_sha256=sha(job_path),
                                  scope='conditional_energy_v2_selected_GPU_only'))
    started = time.monotonic()
    update_seconds = evaluation_seconds = 0.
    engine = None
    try:
        if job['arm'] not in ARMS or not isinstance(job['seed'], int):
            raise ValueError('Unknown arm or missing common fold initialization seed')
        if job['target_steps'] not in CHECKPOINTS[1:] or job['target_steps'] > 20000:
            raise ValueError('Fixed administrative cap/checkpoint exceeded')
        if tuple(job.get('checkpoint_points', CHECKPOINTS)) != CHECKPOINTS:
            raise ValueError('Checkpoint points are fixed across all nine chains')
        hashes = job['source_hashes']
        if not REQUIRED_SOURCES <= set(hashes):
            raise ValueError('The job does not bind all training/model/math source files')
        for name, expected in hashes.items():
            if Path(name).name != name or sha(Path(__file__).parent/name) != expected:
                raise ValueError('Source-file hash verification failed: ' + name)
        math_gate = verify_gate(job['math_gate'], job['math_gate_sha256'])
        contracts = verify_gate(job['contracts_gate'], job['contracts_gate_sha256'])
        if contracts.get('device') != 'cuda' or contracts.get('all_three_actual_folds') is not True \
                or contracts.get('all_nine_contracts_passed') is not True \
                or contracts.get('source_hashes') != hashes \
                or contracts.get('config') != CONFIG \
                or contracts.get('math_gate_sha256') != job['math_gate_sha256'] \
                or job['packet_sha256'] not in contracts.get('packet_sha256s', []):
            raise ValueError('Actual all-fold CUDA contracts do not bind this job')
        if sha(job['packet']) != job['packet_sha256']:
            raise ValueError('Worker data-packet hash mismatch')
        packet = torch.load(job['packet'], map_location='cpu', weights_only=True)
        packet['_input_sha256'] = job['packet_sha256']
        validate_packet(packet)
        if job.get('scope', packet['scope']) != packet['scope']:
            raise ValueError('Job scope and legal FIT packet differ')
        fold = int(packet['scope'].split('_')[1][1:])
        if job['seed'] != contracts['seed_base'] + fold:
            raise ValueError('Arm initialization seed differs from the common approved fold seed')
        resume = None
        if job.get('parent'):
            if sha(job['parent']) != job.get('parent_sha256'):
                raise ValueError('New-phase continuation parent hash mismatch')
            resume = torch.load(job['parent'], map_location='cpu', weights_only=True)
        elif job.get('parent_sha256'):
            raise ValueError('A parent hash without a parent path is invalid')
        configure(job.get('torch_num_threads', 2))
        if not torch.cuda.is_available():
            raise RuntimeError('Research workers require the approved CUDA device')
        device = job.get('device', 'cuda:0')
        selected_device = torch.device(device)
        if selected_device.type != 'cuda':
            raise ValueError('Research segment must use the approved CUDA device')
        if selected_device.index is None:
            selected_device = torch.device('cuda:0')
            device = str(selected_device)
        torch.cuda.set_device(selected_device)
        torch.cuda.init()
        block_network()
        engine = FreshTraining(packet, job['arm'], seed=job['seed'], device=device,
                               resume=resume, source_hashes=hashes)
        if not 0 <= engine.steps < job['target_steps']:
            raise ValueError('Continuation must advance a prior checkpoint')
        initial_step = engine.steps
        torch.cuda.reset_peak_memory_stats(selected_device)
        torch.cuda.synchronize(selected_device)
        checkpoint_records = []

        def checkpoint(step: int) -> None:
            nonlocal evaluation_seconds
            before = tree_hash(engine.state())
            checkpoint_path = out/f'step{step:05d}.pt'
            checkpoint_info = engine.save(checkpoint_path)
            eval_start = time.monotonic()
            prediction_path = out/f'prediction{step:05d}.npz'
            save_prediction(prediction_path, engine.predict(), packet['query_ids'])
            fit = engine.evaluate_fit()
            write(out/f'FIT_EVAL{step:05d}.json', fit)
            torch.cuda.synchronize(selected_device)
            evaluation_seconds += time.monotonic() - eval_start
            if tree_hash(engine.state()) != before:
                raise RuntimeError('Evaluation changed the resumable model/optimizer/RNG state')
            checkpoint_records.append(dict(step=step, checkpoint=checkpoint_info,
                                            prediction_sha256=sha(prediction_path),
                                            FIT_evaluation_sha256=sha(out/f'FIT_EVAL{step:05d}.json'),
                                            query_truth_physically_absent=True,
                                            evaluation_left_training_state_exact=True))
            print(json.dumps(dict(id=job['id'], arm=job['arm'], completed_steps=step,
                                  FIT_loss=fit['FIT_loss'], checkpoint_saved=True),
                             ensure_ascii=False, allow_nan=False), flush=True)

        if initial_step == 0:
            checkpoint(0)
        for step in range(initial_step + 1, job['target_steps'] + 1):
            train_start = time.monotonic()
            row = engine.update()
            torch.cuda.synchronize(selected_device)
            update_seconds += time.monotonic() - train_start
            if step % 100 == 0 or step == job['target_steps']:
                recovery = engine.save(out/'recovery.pt')
                write(out/'PROGRESS.json', dict(id=job['id'], arm=job['arm'], steps=step,
                      latest_FIT_batch=row, recovery=recovery,
                      elapsed_seconds=time.monotonic()-started,
                      training_update_seconds=update_seconds,
                      updates_per_second=(step-initial_step)/update_seconds,
                      peak_GPU_allocated_MiB=torch.cuda.max_memory_allocated(selected_device)/1024**2,
                      query_truth_physically_absent=True))
            if step in CHECKPOINTS:
                checkpoint(step)
        final_path = out/f'step{engine.steps:05d}.pt'
        if not final_path.is_file():
            raise RuntimeError('The final complete checkpoint is missing')
        write(out/'STAGES.json', engine.trace)
        final_state = engine.state()
        for name, expected in hashes.items():
            if sha(Path(__file__).parent/name) != expected:
                raise RuntimeError('Frozen source changed during the worker segment')
        write(out/'RESULT.json', dict(id=job['id'], arm=job['arm'], scope=packet['scope'],
              seed=job['seed'], initial_steps=initial_step, completed_steps=engine.steps,
              segment_updates=engine.steps-initial_step, fixed_administrative_cap=20000,
              source_hashes=hashes, packet_sha256=job['packet_sha256'],
              parent_sha256=job.get('parent_sha256'), job_sha256=sha(job_path),
              math_gate_sha256=job['math_gate_sha256'],
              contracts_gate_sha256=job['contracts_gate_sha256'],
              checkpoint=str(final_path), checkpoint_sha256=sha(final_path),
              prediction_sha256=sha(out/f'prediction{engine.steps:05d}.npz'),
              FIT_evaluation_sha256=sha(out/f'FIT_EVAL{engine.steps:05d}.json'),
              complete_state_sha256=tree_hash(final_state),
              parameter_sha256=final_state['model_sha256'],
              optimizer_sha256=tree_hash(final_state['optimizer']),
              initial_parameter_sha256=engine.initial_parameter_sha256,
              trace_sha256=sha(out/'STAGES.json'), trace_rows=len(engine.trace),
              checkpoint_records=checkpoint_records, config=CONFIG,
              dtype='torch.float64', model_gradients_and_predictions_finite=True,
              query_truth_physically_absent=True, query_truth_accessed=False,
              model_initialization='from_scratch_not_legacy_episode_state',
              complete_model_optimizer_numpy_sampler_CPU_CUDA_RNG_saved=True,
              elapsed_seconds=time.monotonic()-started,
              training_update_seconds=update_seconds, evaluation_seconds=evaluation_seconds,
              updates_per_second=(engine.steps-initial_step)/update_seconds,
              end_to_end_updates_per_second=(engine.steps-initial_step)/(time.monotonic()-started),
              peak_GPU_allocated_MiB=torch.cuda.max_memory_allocated(selected_device)/1024**2,
              torch_num_threads=torch.get_num_threads(), CUDA_device=torch.cuda.get_device_name(selected_device),
              torch_version=torch.__version__, CUDA_runtime=torch.version.cuda,
              network_disabled_for_training=True))
    except Exception as error:
        write(out/'FAILED.json', dict(id=job.get('id'), arm=job.get('arm'),
              completed_steps=engine.steps if engine is not None else None,
              exception_type=type(error).__name__, reason=str(error),
              traceback=traceback.format_exc(), fail_closed=True,
              solver_tolerance_or_model_repair_attempted=False,
              elapsed_seconds=time.monotonic()-started))
        raise
    finally:
        (out/'RUN.lock').unlink(missing_ok=True)


if __name__ == '__main__':
    main()
