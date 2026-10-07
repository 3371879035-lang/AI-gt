"""Fixed CPU-only actual-packet engineering gate; never a research training runner.

At most two optimizer updates per independent trajectory; fixed checks only.
No query labels or local score are loaded. Fresh saved inference emits only a
digest. Every actual optimizer/backward call is counted in this process.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE/'source'))
import numpy as np
import psutil
import torch
import source_engine as base
from sam_engine import FreshSAM, METHODS, _scaled_global_geometry

PARENT = Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003\conditional_energy_v2')
PACKET_HASHES = {
    'repeat_f0_inner': '7572bc50c2592f78d24416eac938cf88c2fe968a36728b2229616f34a5366042',
    'repeat_f1_inner': 'c231a3018b8ee37bab6b03f3a3e47ad85f4ba24fc6a40617a4f91fa7981e9446',
    'repeat_f2_inner': '9ca7428bf9ed086912de4ba1142562ea28425cf4e50d24369270e6ef80f13e2c'}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def cpu_resource_guard():
    own = psutil.Process(os.getpid())
    if sys.executable.lower() != r'D:\python\python.exe'.lower():
        raise RuntimeError('Only the existing authorized Dpython is permitted')
    allowed = own.cpu_affinity()
    own.cpu_affinity([min(allowed)])
    if os.name == 'nt':
        own.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        if own.nice() != psutil.BELOW_NORMAL_PRIORITY_CLASS:
            raise RuntimeError('Own priority was not lowered')
    base.configure(threads=1)
    return dict(pid=own.pid, create_time=own.create_time(), executable=own.exe(),
                command_line=own.cmdline(), cpu_affinity=own.cpu_affinity(),
                priority=str(own.nice()), torch_threads=torch.get_num_threads(),
                torch_interop_threads=torch.get_num_interop_threads(), CPU_only=True)


def sources():
    result = {p.name:base.sha(p) for p in sorted((HERE/'source').glob('*.py'))}
    copy_receipt = read_json(HERE/'SOURCE_COPY_RECEIPT.json')
    for name, record in copy_receipt['sources'].items():
        if result[name] != record['sha256'] or base.sha(record['source']) != record['sha256']:
            raise RuntimeError('Private/copied frozen source differs: '+name)
    return result


def load_packet(scope):
    path = PARENT/'input_packets'/(scope+'.pt')
    expected = PACKET_HASHES[scope]
    if base.sha(path) != expected:
        raise RuntimeError('Known immutable packet hash differs')
    packet = torch.load(path, map_location='cpu', weights_only=True)
    packet['_input_sha256'] = expected
    base.validate_packet(packet)
    if len(packet['fit_ids']) != 1468 or len(packet['query_ids']) != 368 or packet['scope'] != scope:
        raise RuntimeError('Exact current fold scope is required')
    return packet


def predict_hash(net):
    value = net.predict()
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def same_base_training_state(a, b):
    keys = ('model','optimizer','rows_rng','torch_cpu_rng','torch_cuda_rng',
            'module_training_modes','steps','initial_parameter_sha256',
            'input_packet_sha256','source_hashes','config')
    return all(base.tree_hash(a[k]) == base.tree_hash(b[k]) for k in keys)


def rejected(function, expected=(ValueError, RuntimeError)):
    try:
        function()
    except expected:
        return True
    return False


def decode(request_path):
    identity = cpu_resource_guard()
    request = read_json(request_path)
    src = sources()
    if src != request['source_hashes'] or base.sha(request['checkpoint']) != request['checkpoint_sha256']:
        raise RuntimeError('Fresh decoder source/checkpoint binding differs')
    packet = load_packet(request['scope'])
    state = torch.load(request['checkpoint'], map_location='cpu', weights_only=False)
    net = FreshSAM(packet, request['method'], seed=request['seed'], device='cpu',
                   resume=state, source_hashes=src)
    state_hash = base.tree_hash(net.state())
    prediction_sha = predict_hash(net)
    if state_hash != request['state_sha256'] or prediction_sha != request['prediction_sha256']:
        raise RuntimeError('Fresh saved decoder/state differs')
    print(json.dumps(dict(passed=True, state_exact=True, saved_inference_exact=True,
                         prediction_sha256=prediction_sha, identity=identity,
                         optimizer_updates=0, query_truth_read=False), ensure_ascii=False))


def gate():
    identity = cpu_resource_guard()
    output = HERE/'ENGINEERING_GATE_CPU.json'
    if output.exists() or (HERE/'ENGINEERING_PID.json').exists():
        raise FileExistsError('Engineering evidence must not be overwritten')
    src = sources()
    base.write(HERE/'ENGINEERING_PID.json', dict(identity=identity, source_hashes=src,
               entry_source_sha256=base.sha(__file__), started_at_utc=datetime.now(timezone.utc).isoformat(),
               fixed_engineering_cap_two_updates_per_trajectory=True, research_training=False))
    counts = dict(actual_AdamW_calls=0, actual_backward_calls=0)
    old_step, old_backward = torch.optim.AdamW.step, torch.autograd.backward
    def counted_step(*a, **k):
        value = old_step(*a, **k)
        counts['actual_AdamW_calls'] += 1
        return value
    def counted_backward(*a, **k):
        value = old_backward(*a, **k)
        counts['actual_backward_calls'] += 1
        return value
    torch.optim.AdamW.step, torch.autograd.backward = counted_step, counted_backward
    checks, fold_records = {}, []
    try:
        smallest = float(np.nextafter(0.,1.))
        synthetic_grad = torch.tensor([smallest,smallest],dtype=torch.float64)
        scale, scaled_norm, _ = _scaled_global_geometry([('synthetic',torch.zeros_like(synthetic_grad),synthetic_grad)])
        synthetic_delta = .05*((synthetic_grad/scale)/scaled_norm)
        expected_delta = torch.full_like(synthetic_grad,.05/np.sqrt(2.))
        assert float((synthetic_delta-expected_delta).abs().max())<1e-16
        assert abs(float(synthetic_delta.norm())-.05)<1e-15
        checks['Torch_smallest_subnormal_scaled_geometry_matches_analytic'] = dict(passed=True)
        for fold in range(3):
            scope, seed = f'repeat_f{fold}_inner', 263003+fold
            packet = load_packet(scope)
            ordinary = base.FreshTraining(packet, 'transformer_mae', seed=seed, device='cpu', source_hashes=src)
            ordinary.update()
            ordinary.update()
            ordinary_state = ordinary.state()
            own_fold = dict(scope=scope, packet_sha256=packet['_input_sha256'], seed=seed,
                            FIT_rows=1468, query_rows=368,
                            FIT_ids_sha256=packet['provenance']['source_FIT_ids_sha256'], methods={})
            for method in METHODS:
                before_steps = counts.copy()
                full = FreshSAM(packet, method, seed=seed, device='cpu', source_hashes=src)
                initial_unused = {n:p.detach().clone() for n,p in full.net.named_parameters()
                                  if not n.startswith(('energy.condition1.','energy.condition2.','energy.linear_head.'))}
                full.update()
                full.update()
                full_state = full.state()
                full_pred_sha = predict_hash(full)
                split = FreshSAM(packet, method, seed=seed, device='cpu', source_hashes=src)
                split.update()
                one = split.state()
                resume = FreshSAM(packet, method, seed=seed, device='cpu', resume=one, source_hashes=src)
                resume.update()
                split_state = resume.state()
                assert base.tree_hash(full_state) == base.tree_hash(split_state)
                assert full_pred_sha == predict_hash(resume)
                for name, value in initial_unused.items():
                    current = dict(full.net.named_parameters())[name].detach()
                    assert current.numpy().tobytes() == value.numpy().tobytes()
                    assert dict(full.net.named_parameters())[name].grad is None
                assert all(t['active_parameter_scalars']==20450 and t['active_parameter_tensors']==35
                           and t['inactive_parameter_tensors']==16 and t['optimizer_updates_this_step']==1
                           and t['FIT_forward_backward_passes_this_step']==2 for t in full.trace)
                if method == 'rho0_doublepass':
                    assert same_base_training_state(ordinary_state, full_state)
                    assert [t['sampled_FIT_indices_sha256'] for t in ordinary.trace] == \
                           [t['sampled_FIT_indices_sha256'] for t in full.trace]
                    assert [t['FIT_loss'] for t in ordinary.trace] == [t['FIT_loss'] for t in full.trace]
                    assert predict_hash(ordinary) == full_pred_sha
                checkpoint_dir = HERE/'private_engineering_states'/scope/method
                checkpoint_dir.mkdir(parents=True,exist_ok=True)
                checkpoint = checkpoint_dir/'state_two_engineering_updates.pt'
                saved = full.save(checkpoint)
                request = dict(scope=scope, method=method, seed=seed, source_hashes=src,
                               checkpoint=str(checkpoint), checkpoint_sha256=saved['sha256'],
                               state_sha256=base.tree_hash(full_state), prediction_sha256=full_pred_sha)
                request_path = checkpoint_dir/'FRESH_DECODER_REQUEST.json'
                base.write(request_path,request)
                process = subprocess.run([sys.executable,'-X','utf8','-B',str(Path(__file__).resolve()),
                                          '--decode',str(request_path)],capture_output=True,text=True,
                                         encoding='utf-8',timeout=60,
                                         env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
                if process.returncode:
                    raise RuntimeError('Fresh own decoder failed: '+process.stderr[-1500:])
                child = json.loads(process.stdout)
                assert child['passed'] and child['optimizer_updates']==0
                base.write(checkpoint_dir/'FRESH_DECODER_RESULT.json',child)
                changed_protocol = copy.deepcopy(full_state)
                changed_protocol['sam_protocol']['rho'] = .1
                assert rejected(lambda: FreshSAM(packet,method,seed=seed,device='cpu',
                                                 resume=changed_protocol,source_hashes=src))
                assert rejected(lambda: FreshSAM(packet,method,seed=seed+1,device='cpu',
                                                 resume=full_state,source_hashes=src))
                different_scope = copy.deepcopy(packet)
                different_scope['scope'] = f'repeat_f{(fold+1)%3}_inner'
                assert rejected(lambda: FreshSAM(different_scope,method,seed=seed,device='cpu',
                                                 resume=full_state,source_hashes=src))
                own_fold['methods'][method] = dict(same_device_split_resume_complete_state_exact=True,
                    fresh_decoder_exact=True,
                    CPU_only=True, engineering_updates=counts['actual_AdamW_calls']-before_steps['actual_AdamW_calls'],
                    engineering_backward_calls=counts['actual_backward_calls']-before_steps['actual_backward_calls'],
                    rho0_ordinary_trajectory_exact=method=='rho0_doublepass',
                    unused_branch_parameters_and_None_grad_exact=True, active_zero_parameters_not_frozen=True,
                    state_sha256=base.tree_hash(full_state), prediction_sha256=full_pred_sha,
                    actual_steps=full.steps, cumulative_gradient_passes=4,
                    alternate_protocol_seed_scope_resume_rejected=True)
            fold_records.append(own_fold)
        # No model/packet is loaded outside these current three scopes.
        sys.path.insert(0,str(HERE))
        from check_isolation import check_isolation
        checks['query_and_FIT_scope_isolation'] = check_isolation(load_packet('repeat_f0_inner'),FreshSAM,src)
        failure_packet = load_packet('repeat_f0_inner')
        failure_model = FreshSAM(failure_packet,'sam_rho005',seed=263003,device='cpu',source_hashes=src)
        original_hash = base.tensor_hash(failure_model.net.state_dict())
        genuine_loss = failure_model.net.train_loss
        calls = [0]
        def injected_loss(*args):
            calls[0] += 1
            if calls[0] == 2:
                raise RuntimeError('synthetic second-pass exception')
            return genuine_loss(*args)
        failure_model.net.train_loss = injected_loss
        before_failure = counts.copy()
        assert rejected(failure_model.update)
        assert base.tensor_hash(failure_model.net.state_dict()) == original_hash
        assert failure_model.steps == 0 and counts['actual_AdamW_calls']==before_failure['actual_AdamW_calls']
        assert rejected(failure_model.state) and rejected(failure_model.update)
        checks['second_pass_exception_exact_restore_and_poisoned_state'] = dict(passed=True, AdamW_updates=0,
            actual_backward_calls=counts['actual_backward_calls']-before_failure['actual_backward_calls'])
        assert sources()==src
        assert all(base.sha(PARENT/'input_packets'/(scope+'.pt'))==digest for scope,digest in PACKET_HASHES.items())
        checks['private_sources_parent_sources_and_packets_unchanged'] = dict(passed=True)
        # 3 folds x (ordinary2 + two methods x (full2 + split1 + resumed1)) = 30,
        # plus two-method isolation pairs of 2+2 updates = 8. The exception adds
        # one backward but zero optimizer steps. No engineering score is computed.
        assert counts['actual_AdamW_calls']==38 and counts['actual_backward_calls']==71
        receipt = dict(schema='cold_SAM_CPU_actual_packet_engineering_gate_v1', passed=True,
            completed_at_utc=datetime.now(timezone.utc).isoformat(), identity=identity,
            source_hashes=src, gate_entry_sha256=base.sha(__file__),
            isolation_entry_sha256=base.sha(HERE/'check_isolation.py'),
            original_representation_copied_byteexact=True, fixed_two_update_independent_trajectories=True,
            fold_records=fold_records, checks=checks, actual_call_counts=counts,
            research_training_updates=0, engineering_model_updates=counts['actual_AdamW_calls'],
            engineering_first_second_passes=counts['actual_backward_calls'],
            engineering_saved_states_are_not_research_candidates=True,
            all_six_fresh_process_saved_inference_exact=True,
            query_truth_read=False, outer_truth_read=False, GPU_used=False,
            local_or_official_score_computed=False, current_frozen_sources_edited=False,
            full_research_worker_controller_freeze_or_training_implemented=False,
            limitations=['CPU actual-packet engineering, not CUDA byteexact verification.',
                         'No quality evidence, no local score, no scientific promotion.',
                         'Research worker launch/hashbound producer, CUDA integration and freeze still required.'])
        base.write(output,receipt)
        print(json.dumps(dict(passed=True, receipt=str(output), sha256=base.sha(output), actual_call_counts=counts,
                              research_training_updates=0, GPU_used=False),ensure_ascii=False))
    except BaseException as error:
        base.write(HERE/'ENGINEERING_GATE_FAILED.json', dict(passed=False,error=repr(error),actual_call_counts=counts,
            identity=identity,source_hashes=src,query_truth_read=False,GPU_used=False,research_training_updates=0))
        raise
    finally:
        torch.optim.AdamW.step, torch.autograd.backward = old_step, old_backward


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--decode')
    args=parser.parse_args()
    if args.decode:
        decode(args.decode)
    else:
        gate()


if __name__=='__main__':
    main()
