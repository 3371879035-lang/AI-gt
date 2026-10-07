"""Explicitly invoked fixed-f0 cold SAM research scheduler; never trains itself.

Two fresh, sequential children each have a fixed 1000-update target. A successful
run therefore contains exactly 2000 AdamW research updates and 4000 FIT backward
passes. The controller has no resume, retry, metric, selection, fold or budget
option. It imports no model/GPU library and inspects no unrelated process.
Writing or importing this module starts nothing; only its explicit CLI runs.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

import runtime_common


METHODS = ('rho0_doublepass', 'sam_rho005')
FIXED_PLAN = dict(scope='repeat_f0_inner', seed=263003, methods=list(METHODS),
                  target_steps=1000, checkpoint_points=[0, 500, 1000],
                  total_updates=2000, max_threads=2, device='cuda:0')
CONFIG = dict(batch_size=128, learning_rate=1e-3, weight_decay=1e-4,
              gradient_clip=10., dtype='torch.float64', initialization='from_scratch',
              optimizer='AdamW', foreach=False, fused=False, inference_chunk=128)
SOURCE_PATHS = ('source/source_engine.py', 'source/model.py', 'source/primitive.py',
                'source/sam_engine.py', 'runtime_common.py', 'research_worker.py',
                'research_controller.py', 'cuda_contract_gate.py')
ROOT_CLOSED_REVIEW_SHA = '0f9630c54552470067cfd72687d07c1ab952179c0e6092854cc86d1e42e68d99'


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _digest(value, field):
    if not isinstance(value, str) or len(value) != 64 \
            or any(character not in '0123456789abcdef' for character in value):
        raise ValueError('Missing concrete SHA256: ' + field)
    return value


def _absolute(value, label, *, exists):
    path = Path(value)
    if not path.is_absolute():
        raise ValueError(label + ' must be an absolute path')
    return path.resolve(strict=exists)


def _inside(path, directory):
    try:
        path.relative_to(directory)
    except ValueError:
        return False
    return True


def _write_new(path, value):
    """Write one new receipt in the controller's newly owned output directory."""
    path = Path(path)
    temporary = path.with_name(path.name + '.partial')
    if path.exists():
        raise FileExistsError('An existing receipt may not be replaced: ' + str(path))
    with temporary.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    if path.exists():
        raise FileExistsError('Receipt appeared during write: ' + str(path))
    os.replace(temporary, path)


def _capsule_inventory(capsule):
    expected = {'CAPSULE.json', 'input_packet.pt', *SOURCE_PATHS}
    actual_files, actual_directories = set(), set()
    if capsule.is_symlink():
        raise ValueError('Private capsule must not be a symbolic link')
    for path in capsule.rglob('*'):
        if path.is_symlink() or (hasattr(path, 'is_junction') and path.is_junction()):
            raise ValueError('Private capsule links/junctions are prohibited')
        relative = path.relative_to(capsule).as_posix()
        if path.is_file():
            actual_files.add(relative)
        elif path.is_dir():
            actual_directories.add(relative)
        else:
            raise ValueError('Private capsule contains a nonregular filesystem entry')
    if actual_files != expected or actual_directories != {'source'}:
        raise ValueError('Private capsule has missing or unlisted files/directories')


def _validate_binding(capsule, freeze_path):
    # Reject links and unknown physical contents before hashing any capsule file.
    _capsule_inventory(capsule)
    manifest, freeze, freeze_sha = runtime_common.validate_freeze(capsule, freeze_path)
    checked_manifest, manifest_sha = runtime_common.validate_capsule(capsule)
    if manifest != checked_manifest:
        raise ValueError('Capsule changed during prerequisite validation')
    if freeze.get('schema') != 'cold_sam_research_freeze_v1' or freeze.get('status') != 'valid':
        raise ValueError('A valid independent research freeze is required')
    if manifest.get('schema') != 'cold_sam_private_capsule_v1':
        raise ValueError('Unknown private capsule schema')
    if manifest.get('plan') != FIXED_PLAN:
        raise ValueError('Only the fixed f0 2000-update plan is permitted')
    for key, expected in FIXED_PLAN.items():
        if freeze.get(key) != expected:
            raise ValueError('Freeze differs from the fixed plan: ' + key)
    packet = manifest.get('packet', {})
    if packet.get('file') != 'input_packet.pt' or packet.get('scope') != 'repeat_f0_inner' \
            or packet.get('FIT_rows') != 1468 or packet.get('query_rows') != 368 \
            or packet.get('query_truth_physically_absent') is not True:
        raise ValueError('Only the exact f0 FIT/query-feature capsule is permitted')
    packet_sha = _digest(packet.get('sha256'), 'packet.sha256')
    _digest(packet.get('FIT_ids_sha256'), 'packet.FIT_ids_sha256')
    if freeze.get('packet_sha256') != packet_sha \
            or freeze.get('capsule_manifest_sha256') != manifest_sha \
            or freeze.get('source_hashes') != manifest.get('source_hashes'):
        raise ValueError('Freeze/capsule/packet/source bindings differ')
    if freeze.get('root_closed_review_sha256') != ROOT_CLOSED_REVIEW_SHA \
            or freeze.get('proposal_sha256') != manifest.get('prerequisites', {}).get('proposal_sha256'):
        raise ValueError('Closed root review or independent proposal binding differs')
    _digest(freeze_sha, 'freeze_sha256')
    _digest(manifest_sha, 'capsule_manifest_sha256')
    gate = freeze.get('final_cuda_gate')
    if not isinstance(gate, dict) or set(gate) != {'path', 'sha256'}:
        raise ValueError('The final CUDA gate must have one concrete path and digest')
    gate_path = _absolute(gate['path'], 'final CUDA gate', exists=True)
    if not gate_path.is_file() or _sha(gate_path) != _digest(gate['sha256'], 'final_cuda_gate.sha256'):
        raise ValueError('Final CUDA gate file differs from the frozen prerequisite')
    hashes = manifest['source_hashes']
    for name, executing_file in (
            ('research_controller.py', Path(__file__).resolve()),
            ('runtime_common.py', Path(runtime_common.__file__).resolve())):
        expected = _digest(hashes.get(name), 'source_hashes.' + name)
        if _sha(executing_file) != expected:
            raise ValueError('Executing source differs from the private capsule: ' + name)
    return manifest, freeze, freeze_sha, manifest_sha


def _verify_result(path, *, output, method, manifest, freeze_sha, manifest_sha):
    # Frozen worker RESULT contains only aggregate execution/decoder digests,
    # never query truth, row predictions, or a query metric. No logs are read.
    with path.open('r', encoding='utf-8') as stream:
        result = json.load(stream)
    if not isinstance(result, dict) or result.get('status') != 'complete':
        raise ValueError('Worker did not return a complete execution receipt')
    for key, expected in (
            ('method', method), ('scope', 'repeat_f0_inner'), ('seed', 263003),
            ('initial_steps', 0), ('completed_steps', 1000), ('segment_updates', 1000),
            ('cumulative_gradient_passes', 2000), ('AdamW_steps_this_process', 1000),
            ('backward_calls_this_process', 2000), ('device', 'cuda:0'),
            ('packet_sha256', manifest['packet']['sha256']),
            ('source_hashes', manifest['source_hashes']), ('config', CONFIG),
            ('freeze_sha256', freeze_sha), ('capsule_manifest_sha256', manifest_sha)):
        if result.get(key) != expected:
            raise ValueError('Worker result differs from the fixed fresh protocol: ' + key)
    _digest(result.get('initial_parameter_sha256'), 'initial_parameter_sha256')
    checkpoint_sha = _digest(result.get('checkpoint_sha256'), 'checkpoint_sha256')
    _digest(result.get('prediction_sha256'), 'prediction_sha256')
    _digest(result.get('prediction_array_sha256'), 'prediction_array_sha256')
    checkpoint = _absolute(result.get('checkpoint', ''), 'worker checkpoint', exists=True)
    if not checkpoint.is_file() or not _inside(checkpoint, output) \
            or _sha(checkpoint) != checkpoint_sha:
        raise ValueError('Final checkpoint is outside this child output or has changed')
    if result.get('schema') != 'cold_sam_fixed_f0_research_result_v1' \
            or result.get('fixed_checkpoint_points') != [0, 500, 1000] \
            or result.get('query_truth_physically_absent') is not True \
            or result.get('query_truth_accessed') is not False \
            or result.get('query_metric_calculated') is not False \
            or result.get('teacher_or_legacy_state_used') is not False \
            or result.get('actual_optimizer_RNG_continuation') is not False \
            or result.get('torch_num_threads') != 2:
        raise ValueError('Worker result has an unfrozen research or isolation interpretation')
    records = result.get('checkpoint_records')
    if not isinstance(records, list) or len(records) != 3 \
            or [record.get('step') for record in records] != [0, 500, 1000]:
        raise ValueError('Worker did not save exactly the three frozen checkpoints')
    for record in records:
        checkpoint = _absolute(record.get('checkpoint', ''), 'saved checkpoint', exists=True)
        if not checkpoint.is_file() or not _inside(checkpoint, output) \
                or _sha(checkpoint) != _digest(record.get('checkpoint_sha256'), 'saved checkpoint digest'):
            raise ValueError('A saved checkpoint is outside the child output or has changed')
        for name in ('complete_state_sha256', 'prediction_array_sha256', 'prediction_sha256'):
            _digest(record.get(name), 'checkpoint_records.' + name)
        if record.get('query_truth_physically_absent') is not True:
            raise ValueError('Saved checkpoint record does not certify query isolation')
        fit_path = _absolute(record.get('FIT_evaluation', ''), 'saved FIT evaluation', exists=True)
        if not fit_path.is_file() or not _inside(fit_path, output):
            raise ValueError('Saved FIT evaluation is outside the child output')
        _digest(record.get('FIT_evaluation_sha256'), 'checkpoint_records.FIT_evaluation_sha256')
    last = records[-1]
    for name in ('checkpoint', 'checkpoint_sha256', 'complete_state_sha256',
                 'prediction_sha256', 'prediction_array_sha256'):
        if result.get(name) != last.get(name):
            raise ValueError('Final worker fields differ from step-1000 checkpoint record: ' + name)
    return result


def _verify_decoder(path, *, record, manifest, freeze_sha, manifest_sha):
    with path.open('r', encoding='utf-8') as stream:
        result = json.load(stream)
    required = dict(passed=True, optimizer_updates=0, query_truth_read=False,
                    source_hashes=manifest['source_hashes'],
                    capsule_manifest_sha256=manifest_sha, freeze_sha256=freeze_sha,
                    complete_state_sha256=record['complete_state_sha256'],
                    prediction_array_sha256=record['prediction_array_sha256'],
                    FIT_evaluation_sha256=record['FIT_evaluation_sha256'], device='cuda:0')
    if not isinstance(result, dict) or any(result.get(key) != value for key, value in required.items()):
        raise ValueError('Fresh saved research decoder did not reproduce the frozen complete state/inference')
    return dict(step=record['step'], receipt_path=str(path), receipt_sha256=_sha(path),
                complete_state_sha256=result['complete_state_sha256'],
                prediction_array_sha256=result['prediction_array_sha256'],
                FIT_evaluation_sha256=result['FIT_evaluation_sha256'],
                optimizer_updates=0, query_truth_read=False, passed=True)


def main():
    parser = argparse.ArgumentParser(description='Run only the fixed two-child f0 cold SAM plan')
    parser.add_argument('--capsule', required=True)
    parser.add_argument('--freeze', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', required=True, choices=['cuda:0'])
    args = parser.parse_args()
    output = None
    manifest = None
    identity = None
    freeze_sha = None
    manifest_sha = None
    finished = []
    active_method = None
    active_child_pid = None
    active_child_kind = None
    stage = 'path_validation'
    try:
        capsule = _absolute(args.capsule, 'capsule', exists=True)
        freeze_path = _absolute(args.freeze, 'freeze', exists=True)
        proposed_output = _absolute(args.output, 'output', exists=False)
        if not capsule.is_dir() or not freeze_path.is_file():
            raise ValueError('Capsule directory and freeze file must exist')
        if _inside(proposed_output, capsule):
            raise ValueError('Research output must be outside the immutable capsule')
        # Existing directories/files are never reused, resumed or overwritten.
        proposed_output.mkdir(parents=True, exist_ok=False)
        output = proposed_output
        stage = 'frozen_prerequisites'
        manifest, freeze, freeze_sha, manifest_sha = _validate_binding(capsule, freeze_path)
        identity = runtime_common.own_identity()
        if not isinstance(identity, dict) or identity.get('pid') != os.getpid():
            raise RuntimeError('Controller identity is not its own current process')
        started = dict(schema='cold_sam_research_controller_started_v1', status='started',
                       at_utc=_utc(), own_process=identity, executable=sys.executable,
                       argv=list(sys.argv), capsule=str(capsule), freeze=str(freeze_path),
                       output=str(output), freeze_sha256=freeze_sha,
                       capsule_manifest_sha256=manifest_sha,
                       packet_sha256=manifest['packet']['sha256'],
                       source_hashes=copy.deepcopy(manifest['source_hashes']),
                       plan=copy.deepcopy(FIXED_PLAN), controller_model_updates=0,
                       query_metrics_read=False, automatic_retries=0)
        # This durable identity/source/budget receipt precedes every child.
        _write_new(output/'CONTROLLER_STARTED.json', started)
        worker = capsule/'research_worker.py'
        for method in METHODS:
            active_method = method
            active_child_pid = None
            active_child_kind = 'research'
            stage = 'revalidate_before_child'
            current_manifest, current_freeze, current_freeze_sha, current_manifest_sha = \
                _validate_binding(capsule, freeze_path)
            if current_manifest != manifest or current_freeze != freeze \
                    or current_freeze_sha != freeze_sha or current_manifest_sha != manifest_sha:
                raise ValueError('Prerequisites changed after the controller start receipt')
            child_output = output/method
            if child_output.exists():
                raise FileExistsError('Each research child must start in a new output directory')
            command = [sys.executable, '-X', 'utf8', '-B', str(worker),
                       '--capsule', str(capsule), '--freeze', str(freeze_path),
                       '--output', str(child_output), '--method', method,
                       '--device', 'cuda:0', '--threads', '2']
            _write_new(output/(method+'_CHILD_PLANNED.json'),
                       dict(schema='cold_sam_research_child_plan_v1', at_utc=_utc(),
                            method=method, argv=command, fresh=True, resume_requested=False,
                            target_updates=1000, freeze_sha256=freeze_sha,
                            capsule_manifest_sha256=manifest_sha,
                            source_hashes=copy.deepcopy(manifest['source_hashes'])))
            child_environment = os.environ.copy()
            child_environment.update(PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1',
                                     OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                                     OPENBLAS_NUM_THREADS='2', NUMEXPR_NUM_THREADS='2',
                                     VECLIB_MAXIMUM_THREADS='2')
            launch_options = dict(cwd=str(capsule), env=child_environment, shell=False,
                                  stdin=subprocess.DEVNULL, stderr=subprocess.STDOUT)
            if os.name == 'nt':
                launch_options['creationflags'] = subprocess.CREATE_NO_WINDOW
            else:
                launch_options['start_new_session'] = True
            stage = 'child_execution'
            # Deliberately avoid subprocess.run/Popen context-manager cleanup:
            # interrupted controllers must never kill or restart a child PID.
            with (output/(method+'_stdout.log')).open('xb') as log:
                child = subprocess.Popen(command, stdout=log, **launch_options)
                active_child_pid = child.pid  # Our directly created child only.
                return_code = child.wait()
            if return_code != 0:
                raise RuntimeError('Research child returned nonzero exit code: ' + str(return_code))
            stage = 'child_receipt_validation'
            result_path = child_output/'RESULT.json'
            result = _verify_result(result_path, output=child_output, method=method,
                                    manifest=manifest, freeze_sha=freeze_sha,
                                    manifest_sha=manifest_sha)
            if finished and (result['initial_parameter_sha256'] != finished[0]['initial_parameter_sha256']
                             or result['config'] != finished[0]['config']):
                raise ValueError('The two cold children differ in initialization or recipe')
            finished.append(dict(method=method, result_path=str(result_path),
                                 result_sha256=_sha(result_path),
                                 initial_parameter_sha256=result['initial_parameter_sha256'],
                                 config=copy.deepcopy(result['config']),
                                 packet_sha256=result['packet_sha256'],
                                 checkpoint=result['checkpoint'],
                                 checkpoint_sha256=result['checkpoint_sha256'],
                                 prediction_sha256=result['prediction_sha256'],
                                 actual_updates=result['AdamW_steps_this_process'],
                                 actual_backward_calls=result['backward_calls_this_process']))
            _write_new(output/(method+'_CHILD_VERIFIED.json'), finished[-1])
            audits = []
            for record in result['checkpoint_records']:
                active_child_pid = None
                active_child_kind = 'saved_decoder_zero_update'
                stage = 'saved_decoder_prerequisite_validation'
                audit_manifest, audit_freeze, audit_freeze_sha, audit_manifest_sha = \
                    _validate_binding(capsule, freeze_path)
                if audit_manifest != manifest or audit_freeze != freeze \
                        or audit_freeze_sha != freeze_sha or audit_manifest_sha != manifest_sha:
                    raise ValueError('Saved-decoder prerequisites changed')
                prefix = method+'_step'+str(record['step']).zfill(6)+'_saved_decoder'
                audit_output = output/(prefix+'.json')
                request_path = output/(prefix+'_REQUEST.json')
                request = dict(research_saved_inference=True, maximum_steps=record['step'],
                               freeze_path=str(freeze_path), source_hashes=copy.deepcopy(manifest['source_hashes']),
                               capsule_manifest_sha256=manifest_sha, method=method, seed=263003,
                               checkpoint=record['checkpoint'], checkpoint_sha256=record['checkpoint_sha256'],
                               complete_state_sha256=record['complete_state_sha256'],
                               prediction_array_sha256=record['prediction_array_sha256'],
                               FIT_evaluation_path=record['FIT_evaluation'],
                               FIT_evaluation_sha256=record['FIT_evaluation_sha256'], output=str(audit_output))
                _write_new(request_path, request)
                audit_command = [sys.executable, '-X', 'utf8', '-B', str(worker),
                                 '--capsule', str(capsule), '--audit-request', str(request_path)]
                stage = 'saved_decoder_execution'
                with (output/(prefix+'_stdout.log')).open('xb') as audit_log:
                    decoder = subprocess.Popen(audit_command, stdout=audit_log, **launch_options)
                    active_child_pid = decoder.pid
                    audit_return_code = decoder.wait()
                if audit_return_code != 0:
                    raise RuntimeError('Fresh saved decoder returned nonzero exit code: '+str(audit_return_code))
                stage = 'saved_decoder_receipt_validation'
                audits.append(_verify_decoder(audit_output, record=record, manifest=manifest,
                                              freeze_sha=freeze_sha, manifest_sha=manifest_sha))
            finished[-1]['saved_decoder_audits'] = audits
            _write_new(output/(method+'_SAVED_DECODERS_VERIFIED.json'),
                       dict(method=method, audits=audits, optimizer_updates=0,
                            query_truth_read=False, all_three_exact=True))
            active_method = None
            active_child_pid = None
            active_child_kind = None
        total_updates = sum(item['actual_updates'] for item in finished)
        total_backward = sum(item['actual_backward_calls'] for item in finished)
        if total_updates != 2000 or total_backward != 4000 or len(finished) != 2:
            raise RuntimeError('Actual completed research accounting differs from the fixed budget')
        stage = 'complete_receipt'
        completed = dict(schema='cold_sam_research_controller_result_v1', status='complete',
                         completed_at_utc=_utc(), own_process=identity,
                         source_hashes=copy.deepcopy(manifest['source_hashes']),
                         packet_sha256=manifest['packet']['sha256'], freeze_sha256=freeze_sha,
                         capsule_manifest_sha256=manifest_sha, plan=copy.deepcopy(FIXED_PLAN),
                         children=finished, actual_updates=total_updates,
                         actual_backward_calls=total_backward, controller_model_updates=0,
                         query_metrics_read=False, automatic_retries=0,
                         fresh_saved_decoder_children=6, saved_decoder_optimizer_updates=0,
                         all_six_saved_decoders_exact=True,
                         adaptive_selection=False, further_research_authorized=False)
        _write_new(output/'RESULT.json', completed)
        print(json.dumps(dict(status='complete', output=str(output), actual_updates=total_updates,
                              actual_backward_calls=total_backward, query_metrics_read=False),
                         ensure_ascii=False, allow_nan=False), flush=True)
        return 0
    except BaseException as error:
        # No process signalling, kill, retry, resumed run, metric or model access.
        # A failed child may have performed a partial segment: report verified
        # completed updates separately and leave unknown partial counts unknown.
        failed = dict(schema='cold_sam_research_controller_failed_v1', status='failed',
                      failed_at_utc=_utc(), stage=stage, own_process=identity,
                      active_method=active_method, directly_created_child_pid=active_child_pid,
                      active_child_kind=active_child_kind,
                      exception_type=type(error).__name__, error=str(error),
                      completed_verified_children=finished,
                      verified_completed_updates=sum(item['actual_updates'] for item in finished),
                      failed_segment_actual_updates='unknown' if active_child_pid is not None
                          and active_child_kind == 'research' else 0,
                      fixed_total_update_cap=2000, controller_model_updates=0,
                      source_hashes=copy.deepcopy(manifest['source_hashes']) if manifest else None,
                      freeze_sha256=freeze_sha, capsule_manifest_sha256=manifest_sha,
                      query_metrics_read=False, automatic_retries=0,
                      process_signals_sent=False)
        if output is not None:
            try:
                _write_new(output/'FAILED.json', failed)
            except Exception as receipt_error:
                print('Could not write new FAILED receipt: '+str(receipt_error), file=sys.stderr, flush=True)
        print(json.dumps(failed, ensure_ascii=False, allow_nan=False), file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
