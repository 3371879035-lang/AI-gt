"""Portable isolated CUDA segment, or zero-update saved decoder audit.

The executable never imports a local metric scorer or query truth. A research
launch needs a root-reviewed NEW freeze and its successful CUDA contract gate.
"""
from __future__ import annotations
import argparse
import ctypes
import datetime as dt
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
for _name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='2'

from source.packet_contract import (METHODS, PROTOCOL, require, sha, tree_hash,
                                    validate_packet, atomic_torch_save, write_new)
SOURCE_FILES=('source/__init__.py','source/packet_contract.py','source/model.py',
              'source/engine.py','research_worker.py','cuda_contract_gate.py')

def own_identity():
    created=None
    if os.name=='nt':
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.GetCurrentProcess.restype=ctypes.c_void_p
        kernel.GetProcessTimes.argtypes=[ctypes.c_void_p]+[ctypes.POINTER(ctypes.c_uint64)]*4
        values=[ctypes.c_uint64() for _ in range(4)]
        require(bool(kernel.GetProcessTimes(kernel.GetCurrentProcess(),*[ctypes.byref(v) for v in values])), 'Own process creation time')
        created=(values[0].value-116444736000000000)/1e7
        kernel.GetCommandLineW.restype=ctypes.c_wchar_p
        command_line=kernel.GetCommandLineW()
    else:
        fields=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()
        created=time.time()-time.clock_gettime(time.CLOCK_BOOTTIME)+int(fields[19])/os.sysconf('SC_CLK_TCK')
        command_line=Path('/proc/self/cmdline').read_bytes().decode('utf-8').split('\0')[:-1]
    return {'pid':os.getpid(),'create_time':created,'exe':str(Path(sys.executable).resolve()),
            'cmdline':command_line,'argv':list(getattr(sys,'orig_argv',sys.argv)),
            'recorded_at_utc':dt.datetime.now(dt.timezone.utc).isoformat()}

def read_json(path):
    require(Path(path).is_absolute(),'Absolute JSON path')
    require(not Path(path).is_symlink(),'JSON symlink refused')
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def validate_capsule(capsule):
    require(not Path(capsule).is_symlink(),'Capsule root symlink refused')
    capsule=Path(capsule).resolve()
    require(capsule.is_dir(),'Capsule directory')
    for path in capsule.rglob('*'):
        require(not path.is_symlink(),'Capsule file/directory symlink refused')
    expected=set(SOURCE_FILES)|{'CAPSULE.json','input_packet.pt'}
    actual={p.relative_to(capsule).as_posix() for p in capsule.rglob('*') if p.is_file()}
    require(actual==expected,'Private physical inventory must contain only own FIT/queryX and frozen source')
    m=read_json(capsule/'CAPSULE.json')
    require(set(m)=={'schema','scope','packet','source_hashes','provenance','plan'}
            and m['schema']=='model_dream_private_capsule_v1','Capsule manifest schema')
    require(set(m['source_hashes'])==set(SOURCE_FILES),'Exact remote source set')
    for name,digest in m['source_hashes'].items():
        require(sha(capsule/name)==digest,'Frozen capsule source '+name)
    require(m['packet']['file']=='input_packet.pt' and m['packet']['query_truth_physically_absent'] is True,'Physical packet contract')
    require(sha(capsule/'input_packet.pt')==m['packet']['sha256'],'Packet bytes')
    require(m['plan']['protocol']==PROTOCOL and m['plan']['methods']==list(METHODS),'Frozen cold protocol')
    require(m['plan']['threads']==2 and m['plan']['device']=='cuda:0','Resource plan')
    return m,sha(capsule/'CAPSULE.json')

def validate_freeze(path,digest,m,manifest_sha):
    require(sha(path)==digest,'New freeze bytes')
    f=read_json(path)
    require(f['schema']=='future_freeze_v1' and f['study_schema']=='model_dream_source_freeze_v1'
            and f['status']=='valid' and f['research_authorized'] is True,'Root-authorized new freeze')
    require(f['protocol']==PROTOCOL and f['policy_evolution_adopted'] is True,'Actual deployed policy protocol')
    require(f['worker_source_hashes']==m['source_hashes'],'Freeze remote source binding')
    descriptor=f['capsules'][m['scope']]
    require(descriptor['manifest_sha256']==manifest_sha and descriptor['packet_sha256']==m['packet']['sha256'],'Own-fold capsule freeze binding')
    for name in ('root_review','engineering_cuda','deployment'):
        reference=f['gates'][name]
        require(sha(reference['path'])==reference['sha256'],'Gate bytes '+name)
        g=read_json(reference['path'])
        require(g['passed'] is True,'Gate must pass '+name)
        if name!='deployment':
            require(g['worker_source_hashes']==m['source_hashes'],'Gate reviewed exact source '+name)
    return f

def json_digest(value):
    import hashlib
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()

def validate_job(job,path,freeze,m):
    required={'schema','chain','scope','method','seed','target_steps','capsule','output','device','threads','resume'}
    require(set(job)==required and job['schema']=='model_dream_worker_job_v1','Closed worker job')
    require(job['scope']==m['scope'] and job['method'] in METHODS and job['chain']==job['scope']+'_'+job['method'],'Own chain scope')
    require(job['seed']==m['plan']['seed'] and job['device']=='cuda:0' and job['threads']==2,'Frozen seed/device/threads')
    target=job['target_steps']
    require(type(target) is int and target in PROTOCOL['segment_targets'],'Fixed segment target')
    if target==6000:
        require(job['resume'] is None and sha(path)==freeze['initial_jobs'][job['chain']]['job_sha256'],'Frozen fresh job')
    else:
        t=freeze['continuation_templates'][job['chain']][str(target)]
        require(json_digest(t['job'])==t['template_sha256'],'Static continuation template')
        static=dict(job); static['resume']=None
        require(static==t['job'],'No continuation method/config/output edit')
        require(job['resume'] is not None,'Continuation needs latest complete state')
    out=Path(job['output'])
    capsule=Path(job['capsule'])
    require(out.is_absolute() and capsule.is_absolute() and not out.resolve().is_relative_to(capsule.resolve()),'Output outside private immutable capsule')
    require(not out.exists(),'Worker alone creates one unique research output; no retry')

def validated_resume(job,freeze_sha,packet_sha,manifest_sha):
    r=job['resume']
    if r is None: return None
    require(set(r)=={'checkpoint','sha256','complete_state_sha256','completed_steps','source_result'},'Resume fields')
    prior=PROTOCOL['segment_targets'][PROTOCOL['segment_targets'].index(job['target_steps'])-1]
    require(r['completed_steps']==prior,'Resume latest segment only')
    sr=r['source_result']
    require(set(sr)=={'path','sha256'} and sha(sr['path'])==sr['sha256'],'Complete parent result binding')
    p=read_json(sr['path'])
    require(p['schema']=='model_dream_worker_result_v1' and p['status']=='complete' and p['completed_steps']==prior,'Complete parent')
    for k,v in {'chain':job['chain'],'scope':job['scope'],'method':job['method'],'seed':job['seed'],
                'packet_sha256':packet_sha,'capsule_manifest_sha256':manifest_sha,'source_freeze_sha256':freeze_sha}.items():
        require(p[k]==v,'Resume identity '+k)
    record=p['checkpoint_records'][-1]
    require(record['step']==prior and record['checkpoint']==r['checkpoint']
            and record['checkpoint_sha256']==r['sha256']
            and record['complete_state_sha256']==r['complete_state_sha256'],'Terminal state only, no rewind')
    require(sha(r['checkpoint'])==r['sha256'],'Saved state bytes')
    import torch
    state=torch.load(r['checkpoint'],map_location='cpu',weights_only=False)
    require(tree_hash(state)==r['complete_state_sha256'] and state['steps']==prior,'Complete saved state')
    return state

def saved_artifacts(model,out,step):
    import numpy as np
    import torch
    prefix=out/f'step_{step:05d}'
    before=tree_hash(model.state())
    prediction=model.predict()
    fit_prediction=model.predict(model.p['fit_x22'],ids=model.p['fit_ids'])
    require(tree_hash(model.state())==before,'Saved decoder cannot mutate full training state')
    ck=prefix.with_suffix('.pt'); state=model.state()
    checkpoint_sha=atomic_torch_save(ck,state)
    pp=Path(str(prefix)+'_prediction.npz')
    require(not pp.exists(),'Prediction output exists')
    np.savez(pp,query_ids=np.asarray(model.p['query_ids']),prediction=prediction.numpy())
    losses=(fit_prediction-model.p['fit_y_physical']).abs().sum(0)/model.p['fit_y_physical'].sum(0)
    ff=Path(str(prefix)+'_FIT.json')
    write_new(ff,{'schema':'model_dream_FIT_diagnostic_v1','step':step,'FIT_local_score':float(100-50*losses.sum()),
                  'FIT_wmape_by_target':losses.tolist(),'FIT_rows':len(model.p['fit_ids']),
                  'FIT_self_value_excluded':True if model.method.startswith('nca_') else None,
                  'FIT_training_diagnostic_not_independent_validation':True,'query_truth_accessed':False})
    return {'step':step,'checkpoint':str(ck),'checkpoint_sha256':checkpoint_sha,
            'complete_state_sha256':tree_hash(state),'prediction':str(pp),'prediction_sha256':sha(pp),
            'prediction_array_sha256':tree_hash(prediction),'FIT_evaluation':str(ff),'FIT_evaluation_sha256':sha(ff)}

def audit_saved(request_path,freeze_path,freeze_sha):
    """Fresh decoder, same saved state. Zero backward and zero AdamW calls."""
    request=read_json(request_path)
    require(set(request)=={'schema','capsule','source_result','checkpoint_record','output'}
            and request['schema']=='model_dream_saved_decoder_request_v1','Closed saved decoder request')
    capsule=Path(request['capsule']).resolve()
    require(Path(__file__).resolve()==capsule/'research_worker.py','Audit uses frozen private source')
    m,manifest_sha=validate_capsule(capsule)
    validate_freeze(freeze_path,freeze_sha,m,manifest_sha)
    sr=request['source_result'];require(set(sr)=={'path','sha256'} and sha(sr['path'])==sr['sha256'],'Audit parent result bytes')
    parent=read_json(sr['path'])
    require(parent['schema']=='model_dream_worker_result_v1' and parent['status']=='complete','Completed research segment only')
    for k,v in {'scope':m['scope'],'packet_sha256':m['packet']['sha256'],'capsule_manifest_sha256':manifest_sha,
                'source_freeze_sha256':freeze_sha,'source_hashes':m['source_hashes']}.items():
        require(parent[k]==v,'Audit complete identity '+k)
    record=request['checkpoint_record'];require(record in parent['checkpoint_records'],'Recorded saved checkpoint only')
    for key,hashkey in [('checkpoint','checkpoint_sha256'),('prediction','prediction_sha256'),('FIT_evaluation','FIT_evaluation_sha256')]:
        require(sha(record[key])==record[hashkey],'Saved artifact bytes '+key)
    output=Path(request['output']).resolve()
    require(not output.exists() and not output.is_relative_to(capsule),'Fresh audit output outside capsule')
    write_new(output.with_name(output.stem+'_IDENTITY.json'),{'identity':own_identity(),'request_sha256':sha(request_path),
                'worker_source_hashes':m['source_hashes'],'maximum_AdamW_updates':0,'maximum_backward_calls':0})
    import numpy as np
    import torch
    from source.engine import FreshTraining,configure
    configure(2);require(torch.cuda.is_available(),'CUDA0 saved decoder, no CPU fallback')
    torch.cuda.set_device(0)
    packet=torch.load(capsule/'input_packet.pt',map_location='cpu',weights_only=False);validate_packet(packet)
    state=torch.load(record['checkpoint'],map_location='cpu',weights_only=False)
    require(tree_hash(state)==record['complete_state_sha256'] and state['steps']==record['step'],'Full saved state digest')
    binding={'chain':parent['chain'],'scope':parent['scope'],'source_freeze_sha256':freeze_sha,'capsule_manifest_sha256':manifest_sha}
    model=FreshTraining(packet,parent['method'],seed=parent['seed'],device='cuda:0',packet_sha256=m['packet']['sha256'],
                        source_hashes=m['source_hashes'],resume=state,job_binding=binding)
    require(tree_hash(model.state())==record['complete_state_sha256'],'Every saved parameter/optimizer/RNG/metadata restored')
    before=tree_hash(model.state())
    original_step=torch.optim.AdamW.step;original_backward=torch.Tensor.backward
    def forbidden(*a,**k): raise RuntimeError('Saved decoder audit forbids optimizer/backward')
    torch.optim.AdamW.step=forbidden;torch.Tensor.backward=forbidden
    try:
        prediction=model.predict()
        saved=np.load(record['prediction'],allow_pickle=False)
        require(set(saved.files)=={'query_ids','prediction'} and saved['query_ids'].tolist()==packet['query_ids'],'Saved label-free prediction schema/IDs')
        require(np.array_equal(prediction.numpy(),saved['prediction']) and tree_hash(prediction)==record['prediction_array_sha256'],'Fresh saved decoder byteexact')
        fit_prediction=model.predict(packet['fit_x22'],ids=packet['fit_ids'])
        losses=(fit_prediction-packet['fit_y_physical']).abs().sum(0)/packet['fit_y_physical'].sum(0)
        evaluation=read_json(record['FIT_evaluation'])
        require(evaluation['step']==record['step'] and evaluation['FIT_rows']==len(packet['fit_ids'])
                and evaluation['FIT_local_score']==float(100-50*losses.sum())
                and evaluation['FIT_wmape_by_target']==losses.tolist(),'Fresh FIT diagnostic exact')
        require(tree_hash(model.state())==before,'Saved decoder does not mutate complete training state')
        write_new(output,{'schema':'model_dream_saved_decoder_audit_v1','passed':True,'step':record['step'],
            'chain':parent['chain'],'method':parent['method'],'source_freeze_sha256':freeze_sha,
            'worker_source_hashes':m['source_hashes'],'source_result_sha256':sr['sha256'],
            'checkpoint_sha256':record['checkpoint_sha256'],'complete_state_sha256':before,
            'prediction_array_sha256':record['prediction_array_sha256'],'fresh_decoder_byteexact':True,
            'FIT_diagnostic_exact':True,'training_state_unchanged':True,'actual_AdamW_updates':0,
            'actual_backward_calls':0,'query_truth_read':False})
    finally:
        torch.optim.AdamW.step=original_step;torch.Tensor.backward=original_backward

def execute(job_path,freeze_path,freeze_sha):
    started=time.perf_counter()
    job=read_json(job_path); capsule=Path(job['capsule']).resolve()
    require(Path(__file__).resolve()==capsule/'research_worker.py','Worker must execute isolated capsule source')
    require(not Path(freeze_path).resolve().is_relative_to(capsule),'Freeze outside private source')
    m,manifest_sha=validate_capsule(capsule)
    freeze=validate_freeze(freeze_path,freeze_sha,m,manifest_sha)
    validate_job(job,job_path,freeze,m)
    out=Path(job['output']).resolve(); out.mkdir(parents=True,exist_ok=False)
    write_new(out/'IDENTITY.json',{'schema':'model_dream_worker_identity_v1','identity':own_identity(),
                'source_hashes':m['source_hashes'],'source_freeze_sha256':freeze_sha,
                'job_path':str(job_path),'job_sha256':sha(job_path),'training_started':False})
    try:
        import torch
        from source.engine import FreshTraining,configure
        configure(job['threads'])
        packet=torch.load(capsule/'input_packet.pt',map_location='cpu',weights_only=False)
        validate_packet(packet)
        require(len(packet['fit_ids'])==m['packet']['FIT_rows'] and len(packet['query_ids'])==m['packet']['query_rows'],'Manifest row counts')
        resume=validated_resume(job,freeze_sha,m['packet']['sha256'],manifest_sha)
        require(torch.cuda.is_available(),'CUDA required, no CPU research fallback')
        torch.cuda.set_device(0)
        binding={'chain':job['chain'],'scope':job['scope'],'source_freeze_sha256':freeze_sha,'capsule_manifest_sha256':manifest_sha}
        model=FreshTraining(packet,job['method'],seed=job['seed'],device='cuda:0',packet_sha256=m['packet']['sha256'],
                            source_hashes=m['source_hashes'],resume=resume,job_binding=binding)
    except BaseException as error:
        write_new(out/'FAILED.json',{'schema':'model_dream_execution_failed_v1','status':'invalid_execution_preserved',
            'error_type':type(error).__name__,'error':str(error),'stage':'before_optimizer_and_backward_hooks',
            'AdamW_steps_this_process':0,'backward_calls_this_process':0,'source_freeze_sha256':freeze_sha,
            'not_model_negative_reward':True,'automatic_retry':False})
        raise
    initial=model.steps; counts={'AdamW_steps_this_process':0,'backward_calls_this_process':0}
    original_step=model.optimizer.step; original_backward=torch.Tensor.backward
    def step(*a,**k):
        result=original_step(*a,**k); counts['AdamW_steps_this_process']+=1; return result
    def backward(tensor,*a,**k):
        counts['backward_calls_this_process']+=1; return original_backward(tensor,*a,**k)
    model.optimizer.step=step; torch.Tensor.backward=backward
    records=[]
    try:
        if initial==0: records.append(saved_artifacts(model,out,0))
        while model.steps<job['target_steps']:
            model.update()
            if model.steps in PROTOCOL['checkpoint_steps']:
                records.append(saved_artifacts(model,out,model.steps))
        delta=job['target_steps']-initial
        require(counts['AdamW_steps_this_process']==counts['backward_calls_this_process']==delta,'Actual update/backward budget')
        write_new(out/'RESULT.json',{'schema':'model_dream_worker_result_v1','status':'complete',
            'chain':job['chain'],'scope':job['scope'],'method':job['method'],'seed':job['seed'],
            'initial_steps':initial,'completed_steps':model.steps,'segment_updates':delta,**counts,
            'source_hashes':m['source_hashes'],'config':model.config,
            'initial_parameter_sha256':model.initial_parameter_sha256,'packet_sha256':m['packet']['sha256'],
            'capsule_manifest_sha256':manifest_sha,'source_freeze_sha256':freeze_sha,
            'elapsed_seconds':time.perf_counter()-started,'checkpoint_records':records,
            'query_truth_physically_absent':True,'query_metrics_computed':False,
            'max_allocated_cuda_bytes':torch.cuda.max_memory_allocated()})
    except BaseException as error:
        write_new(out/'FAILED.json',{'schema':'model_dream_execution_failed_v1','status':'invalid_execution_preserved',
                'error_type':type(error).__name__,'error':str(error),'completed_steps':model.steps,**counts,
                'source_freeze_sha256':freeze_sha,'not_model_negative_reward':True,'automatic_retry':False})
        raise
    finally:
        torch.Tensor.backward=original_backward

def main():
    p=argparse.ArgumentParser(); choice=p.add_mutually_exclusive_group(required=True)
    choice.add_argument('--job');choice.add_argument('--audit-request'); p.add_argument('--freeze',required=True)
    p.add_argument('--freeze-sha',required=True)
    a=p.parse_args()
    if a.audit_request: audit_saved(Path(a.audit_request),Path(a.freeze),a.freeze_sha)
    else: execute(Path(a.job),Path(a.freeze),a.freeze_sha)

if __name__=='__main__': main()
