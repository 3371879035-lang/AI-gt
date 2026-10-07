from pathlib import Path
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
