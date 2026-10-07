"""One separately authorized full-FIT Mini@2000, or zero-update GPU decoder."""
from __future__ import annotations
import argparse
import ctypes
import json
import os
from pathlib import Path
import sys
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '2'
from source.packet_contract import sha, tree_hash, require, write_new, atomic_torch_save, validate_packet

SOURCE_FILES = ('source/__init__.py','source/packet_contract.py','source/model.py','source/engine.py','fullfit_worker.py')

def read(path):
    path = Path(path)
    require(path.is_absolute() and not path.is_symlink(), 'Absolute non-symlink metadata')
    return json.loads(path.read_text(encoding='utf-8-sig'))

def identity():
    if os.name == 'nt':
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.GetProcessTimes.argtypes = [ctypes.c_void_p]+[ctypes.POINTER(ctypes.c_uint64)]*4
        values = [ctypes.c_uint64() for _ in range(4)]
        require(bool(kernel.GetProcessTimes(kernel.GetCurrentProcess(),*[ctypes.byref(v) for v in values])), 'Own identity')
        created = (values[0].value-116444736000000000)/1e7
    else:
        fields = Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()
        created = time.time()-time.clock_gettime(time.CLOCK_BOOTTIME)+int(fields[19])/os.sysconf('SC_CLK_TCK')
    return {'pid':os.getpid(),'create_time':created,'exe':str(Path(sys.executable).resolve()),
            'argv':list(getattr(sys,'orig_argv',sys.argv))}

def validate(capsule, freeze_path, freeze_sha):
    capsule = Path(capsule)
    require(capsule.is_absolute() and not capsule.is_symlink(), 'Absolute immutable capsule')
    require(not any(p.is_symlink() for p in capsule.rglob('*')), 'No physical symlinks')
    inventory = {p.relative_to(capsule).as_posix() for p in capsule.rglob('*') if p.is_file()}
    require(inventory == set(SOURCE_FILES)|{'CAPSULE.json','input_packet.pt'}, 'Exactly seven truth-free capsule files')
    manifest = read(capsule/'CAPSULE.json')
    require(manifest['schema'] == 'diagnostic_time_mini_fullfit_capsule_v1', 'New full-FIT capsule schema')
    require(set(manifest['source_hashes']) == set(SOURCE_FILES), 'Frozen worker source set')
    for name,digest in manifest['source_hashes'].items(): require(sha(capsule/name) == digest, 'Frozen source '+name)
    require(sha(capsule/'input_packet.pt') == manifest['packet_sha256'], 'Physical packet hash')
    require(Path(__file__).resolve() == capsule/'fullfit_worker.py', 'Execute actual frozen capsule worker')
    require(sha(freeze_path) == freeze_sha and not Path(freeze_path).resolve().is_relative_to(capsule.resolve()), 'Separate exact new freeze')
    freeze = read(freeze_path)
    require(freeze['schema'] == 'diagnostic_time_mini_fullfit_freeze_v1' and freeze['status'] == 'valid'
            and freeze['fullfit_authorized'] is True, 'Root-authorized separate diagnostic fullfit')
    require(freeze['source_hashes'] == manifest['source_hashes'] and freeze['packet_sha256'] == manifest['packet_sha256']
            and freeze['capsule_manifest_sha256'] == sha(capsule/'CAPSULE.json'), 'Freeze data/source binding')
    require(freeze['method'] == 'tabm_mini_deepen' and freeze['target_steps'] == 2000 and freeze['seed'] == 263103
            and freeze['device'] == 'cuda:0' and freeze['threads'] == 2 and freeze['export_changed_target'] == 'tap_time_len', 'Fixed single recipe')
    review = freeze['root_review']
    require(sha(review['path']) == review['sha256'], 'Root approval bytes')
    approval = read(review['path'])
    require(approval['passed'] is True and approval['fullfit_launch_authorized'] is True
            and approval['source_hashes'] == manifest['source_hashes'] and approval['packet_sha256'] == manifest['packet_sha256'], 'Root reviewed final source and packet')
    return manifest, freeze

def fresh(capsule, manifest, freeze_sha, resume=None):
    import torch
    from source.engine import configure, FreshTraining
    configure(2)
    require(torch.cuda.is_available(), 'No CPU training fallback')
    torch.cuda.set_device(0)
    packet = torch.load(capsule/'input_packet.pt',map_location='cpu',weights_only=False)
    validate_packet(packet)
    return FreshTraining(packet,'tabm_mini_deepen',seed=263103,device='cuda:0',
        packet_sha256=manifest['packet_sha256'],source_hashes=manifest['source_hashes'],resume=resume,
        job_binding={'scope':'official_full_train_test','source_freeze_sha256':freeze_sha,
                     'capsule_manifest_sha256':sha(capsule/'CAPSULE.json')})

def artifacts(model, output, step):
    import numpy as np
    before = tree_hash(model.state())
    prediction = model.predict()
    require(tree_hash(model.state()) == before, 'Prediction cannot change complete training state')
    checkpoint = output/('step_'+str(step).zfill(5)+'.pt')
    digest = atomic_torch_save(checkpoint,model.state())
    predictions = output/('step_'+str(step).zfill(5)+'_prediction.npz')
    require(not predictions.exists(), 'New prediction output')
    np.savez(predictions,query_ids=np.asarray(model.p['query_ids']),prediction=prediction.numpy())
    return {'step':step,'checkpoint':str(checkpoint),'checkpoint_sha256':digest,
            'complete_state_sha256':before,'prediction':str(predictions),'prediction_sha256':sha(predictions),
            'prediction_array_sha256':tree_hash(prediction)}

def train(capsule, freeze_path, freeze_sha, output):
    manifest,freeze = validate(capsule,freeze_path,freeze_sha)
    output = Path(output)
    require(output.is_absolute() and not output.exists() and not output.resolve().is_relative_to(capsule.resolve()), 'Unique fullfit output')
    output.mkdir(parents=True,exist_ok=False)
    write_new(output/'IDENTITY.json',{'identity':identity(),'source_freeze_sha256':freeze_sha,'planned_AdamW_updates':2000})
    counts = {'AdamW_steps_this_process':0,'backward_calls_this_process':0}
    import torch
    original_step = torch.optim.AdamW.step
    original_backward = torch.Tensor.backward
    def step(optimizer,*a,**k):
        result = original_step(optimizer,*a,**k); counts['AdamW_steps_this_process'] += 1; return result
    def backward(tensor,*a,**k):
        counts['backward_calls_this_process'] += 1; return original_backward(tensor,*a,**k)
    started = time.perf_counter()
    try:
        model = fresh(capsule,manifest,freeze_sha)
        records = [artifacts(model,output,0)]
        torch.optim.AdamW.step = step; torch.Tensor.backward = backward
        for _ in range(2000): model.update()
        require(model.steps == counts['AdamW_steps_this_process'] == counts['backward_calls_this_process'] == 2000, 'Exact fixed fullfit budget')
        records.append(artifacts(model,output,2000))
        write_new(output/'RESULT.json',{'schema':'diagnostic_time_mini_fullfit_result_v1','status':'complete',
            'source_freeze_sha256':freeze_sha,'source_hashes':manifest['source_hashes'],'packet_sha256':manifest['packet_sha256'],
            'initial_parameter_sha256':model.initial_parameter_sha256,'config':model.config,
            'FIT_rows':2754,'query_rows':322,'completed_steps':2000,**counts,'checkpoint_records':records,
            'elapsed_seconds':time.perf_counter()-started,'max_allocated_cuda_bytes':torch.cuda.max_memory_allocated(),
            'test_targets_read':False,'test_metrics_computed':False,'official_score':None,'not_claimed_promotion':True})
    except BaseException as error:
        write_new(output/'FAILED.json',{'status':'invalid_execution_preserved','error_type':type(error).__name__,
            'error':str(error),**counts,'source_freeze_sha256':freeze_sha,'automatic_retry':False})
        raise
    finally:
        torch.optim.AdamW.step = original_step; torch.Tensor.backward = original_backward

def audit(capsule, freeze_path, freeze_sha, request_path):
    import torch
    import numpy as np
    manifest,freeze = validate(capsule,freeze_path,freeze_sha)
    request = read(request_path)
    require(set(request) == {'schema','result','result_sha256','output'}, 'Closed saved decoder request')
    require(request['schema'] == 'diagnostic_time_mini_saved_decoder_request_v1' and sha(request['result']) == request['result_sha256'], 'Complete training receipt bytes')
    result = read(request['result'])
    require(result['status'] == 'complete' and result['completed_steps'] == result['AdamW_steps_this_process'] == result['backward_calls_this_process'] == 2000, 'Completed fullfit only')
    require(result['source_hashes'] == manifest['source_hashes'] and result['packet_sha256'] == manifest['packet_sha256']
            and result['source_freeze_sha256'] == freeze_sha, 'Decoder immutable source/data identity')
    record = result['checkpoint_records'][-1]
    require(record['step'] == 2000 and sha(record['checkpoint']) == record['checkpoint_sha256']
            and sha(record['prediction']) == record['prediction_sha256'], 'Saved checkpoint and prediction bytes')
    state = torch.load(record['checkpoint'],map_location='cpu',weights_only=False)
    require(tree_hash(state) == record['complete_state_sha256'], 'Complete optimizer/RNG state digest')
    model = fresh(capsule,manifest,freeze_sha,resume=state)
    require(tree_hash(model.state()) == record['complete_state_sha256'], 'Fresh full restore exact')
    original_step = torch.optim.AdamW.step; original_backward = torch.Tensor.backward
    def forbidden(*a,**k): raise RuntimeError('Saved decoder cannot update/backpropagate')
    torch.optim.AdamW.step = forbidden; torch.Tensor.backward = forbidden
    try:
        prediction = model.predict()
        with np.load(record['prediction'],allow_pickle=False) as saved:
            require(set(saved.files) == {'query_ids','prediction'} and saved['query_ids'].tolist() == model.p['query_ids'], 'Label-free output IDs/schema')
            require(np.array_equal(prediction.numpy(),saved['prediction']) and tree_hash(prediction) == record['prediction_array_sha256'], 'Fresh decoder byteexact')
        require(tree_hash(model.state()) == record['complete_state_sha256'], 'Decoder preserves training state')
        write_new(request['output'],{'schema':'diagnostic_time_mini_saved_decoder_audit_v1','passed':True,
            'identity':identity(),'result_sha256':request['result_sha256'],'source_freeze_sha256':freeze_sha,
            'source_hashes':manifest['source_hashes'],'packet_sha256':manifest['packet_sha256'],
            'checkpoint_sha256':record['checkpoint_sha256'],'complete_state_sha256':record['complete_state_sha256'],
            'prediction_sha256':record['prediction_sha256'],'prediction_array_sha256':record['prediction_array_sha256'],
            'fresh_decoder_byteexact':True,'training_state_unchanged':True,'actual_AdamW_updates':0,
            'actual_backward_calls':0,'test_targets_read':False})
    finally:
        torch.optim.AdamW.step = original_step; torch.Tensor.backward = original_backward

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--capsule',required=True); parser.add_argument('--freeze',required=True)
    parser.add_argument('--freeze-sha',required=True)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--output'); choice.add_argument('--audit-request')
    args = parser.parse_args(); capsule = Path(args.capsule)
    if args.output: train(capsule,Path(args.freeze),args.freeze_sha,args.output)
    else: audit(capsule,Path(args.freeze),args.freeze_sha,args.audit_request)

if __name__ == '__main__': main()
