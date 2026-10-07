"""Exact worker initialization/guard only; never constructs a model or trains."""
import hashlib
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
from remote import run
import runtime_common as c
if sys.executable.lower()!=r'D:\python\python.exe'.lower():raise ValueError('Existing Dpython only')
remote_root='/home/ubuntu/ai_gt_gpu_20261003/cold_sam_f0_v1'
script='''from pathlib import Path
import hashlib,json,os,sys,subprocess
root=Path('/home/ubuntu/ai_gt_gpu_20261003/cold_sam_f0_v1')
diagnostics=root/'exact_worker_packet_path_diagnostic_v2'
diagnostics.mkdir(exist_ok=False)
child_source = r"""from pathlib import Path
import hashlib,inspect,json,os,sys,ctypes
root=Path('/home/ubuntu/ai_gt_gpu_20261003/cold_sam_f0_v1')
sys.path.insert(0,str(root/'capsule'))
import runtime_common as common
import research_worker as worker
capsule=root/'capsule';manifest,manifest_sha=common.validate_capsule(capsule)
output=Path(sys.argv[1]);method=sys.argv[2]
common.write(output.with_name(output.stem+'_PID.json'),dict(own_identity=common.own_identity(),
 method=method,model_constructed=False,AdamW_updates=0,backward_calls=0))
np,torch,base,FreshSAM=worker.load_runtime(capsule)
worker.configure(torch,base,2,'cuda:0');worker.deny_training_network()
worker.restrict_input_loads(torch,np,{capsule/manifest['packet']['file']:manifest['packet']['sha256']})
captured={};original_validate=base.validate_packet
def capture_then_exact(p):
 captured['packet']=p
 return original_validate(p)
base.validate_packet=capture_then_exact
try:
 p=worker.packet(capsule,manifest,torch,base);passed=True;error=None
except Exception as exc:
 p=captured.get('packet');passed=False;error=repr(exc)
assert p is not None
before=base.tensor_hash({k:v for k,v in p.items() if torch.is_tensor(v)})
log=p['fit_y_physical'].log()
rebuilt=(log-p['target_mean'])/p['target_std']
envelope=64*torch.finfo(torch.float64).eps*(1+p['target_mean'].abs()+p['fit_y_physical'].log().abs())/p['target_std']
delta=(rebuilt-p['fit_y_z']).abs()
libm=ctypes.CDLL(None)
env_names=['PYTHONUTF8','PYTHONDONTWRITEBYTECODE','CUBLAS_WORKSPACE_CONFIG','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','ATEN_CPU_CAPABILITY','LD_PRELOAD']
result=dict(schema='exact_worker_packet_guard_path_v2',method_arg=method,passed=passed,error=error,
 capsule_manifest_sha256=manifest_sha,packet_file_sha256=common.sha(capsule/'input_packet.pt'),
 packet_tensor_content_sha256=before,packet_tensor_content_unchanged=before==base.tensor_hash({k:v for k,v in p.items() if torch.is_tensor(v)}),
 actual_modules={name:dict(file=module.__file__,file_sha256=common.sha(module.__file__)) for name,module in
  [('runtime_common',common),('research_worker',worker),('source_engine',base),('sam_engine',sys.modules['sam_engine'])]},
 actual_validate_function_source_sha256=hashlib.sha256(inspect.getsource(original_validate).encode()).hexdigest(),
 actual_validate_function_code_file=original_validate.__code__.co_filename,
 validation_failure_count=int((delta>envelope).sum()),maximum_delta_to_envelope=float((delta/envelope).max()),
 max_standardized_delta=float(delta.max()),FIT_ids_digest=p['provenance']['source_FIT_ids_sha256'],
 configuration=dict(torch_version=torch.__version__,numpy_version=np.__version__,CPU_capability=torch.backends.cpu.get_cpu_capability(),
  torch_threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads(),
  deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),mha_fastpath=torch.backends.mha.get_fastpath_enabled(),
  cuda_device=torch.cuda.current_device(),allow_tf32=torch.backends.cuda.matmul.allow_tf32,
  floating_rounding_mode=int(libm.fegetround()) if hasattr(libm,'fegetround') else None,
  torch_default_dtype=str(torch.get_default_dtype()),torch_default_device=str(torch.get_default_device())),
 actual_environment={n:os.environ.get(n) for n in env_names},
 tensor_meta={k:dict(dtype=str(v.dtype),device=str(v.device),shape=list(v.shape),stride=list(v.stride()),
  contiguous=v.is_contiguous(),storage_offset=v.storage_offset(),data_alignment_mod64=v.data_ptr()%64,
  content_sha256=hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest()) for k,v in p.items() if torch.is_tensor(v)},
 model_constructed=False,AdamW_updates=0,backward_calls=0,query_truth_read=False,score_computed=False,
 CUDA_configure_called=True,no_research_restart=True)
common.write(output,result)
print(json.dumps(dict(passed=passed,method=method,output=str(output),sha256=common.sha(output))))
"""
path=diagnostics/'guard_only_worker.py';path.write_text(child_source,encoding='utf-8')
env=os.environ.copy()
env.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',NUMEXPR_NUM_THREADS='2',VECLIB_MAXIMUM_THREADS='2')
records=[]
for number,method in enumerate(['rho0_doublepass','sam_rho005','sam_rho005']):
 output=diagnostics/f'{number}_{method}.json'
 completed=subprocess.run(['/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python','-X','utf8','-B',str(path),str(output),method],cwd=str(root/'capsule'),env=env,capture_output=True,text=True,timeout=30)
 if completed.returncode:raise RuntimeError(completed.stderr)
 b=output.read_bytes();records.append(dict(receipt=json.loads(b),sha256=hashlib.sha256(b).hexdigest(),output=str(output)))
report=dict(schema='exact_worker_packet_path_DIAGNOSTIC_v2',records=records,model_constructed=False,
 actual_AdamW_updates=0,actual_backward_calls=0,query_truth_read=False,original_capsule_modified=False,
 guard_only_source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),original_failure_not_overwritten=True)
target=diagnostics/'AGGREGATE.json';target.write_text(json.dumps(report,indent=2)+'\\n',encoding='utf-8')
print(json.dumps(dict(receipt=report,sha256=hashlib.sha256(target.read_bytes()).hexdigest(),path=str(target))))
'''
if (HERE/'EXACT_WORKER_PACKET_PATH_DIAGNOSTIC_REMOTE_v2.json').exists():raise FileExistsError('Preserve first exact-path diagnostic')
c.write(HERE/'EXACT_WORKER_PACKET_PATH_DIAGNOSTIC_DISPATCH_v2.json',dict(own_identity=c.own_identity(),
 entry_source_sha256=c.sha(__file__),remote_script_sha256=hashlib.sha256(script.encode()).hexdigest(),
 remote_root=remote_root,model_constructed=False,research_updates=0,backward_calls=0,
 three_fresh_guard_only_processes=True,no_query_truth=True,no_research_restart=True))
wrapper=json.loads(run('/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python -X utf8 -B -',script,timeout=60).decode('utf-8'))
c.write(HERE/'EXACT_WORKER_PACKET_PATH_DIAGNOSTIC_REMOTE_v2.json',wrapper)
print(json.dumps(dict(remote_sha256=wrapper['sha256'],
 results=[dict(method=r['receipt']['method_arg'],passed=r['receipt']['passed'],error=r['receipt']['error'],
 max_delta_to_envelope=r['receipt']['maximum_delta_to_envelope'],packet_tensors_sha=r['receipt']['packet_tensor_content_sha256'])
 for r in wrapper['receipt']['records']]),ensure_ascii=False,indent=2))
