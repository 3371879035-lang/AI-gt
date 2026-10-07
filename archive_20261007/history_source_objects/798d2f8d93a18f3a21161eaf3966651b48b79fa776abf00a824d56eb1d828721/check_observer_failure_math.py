"""FIT-only negative guard check; zero model, training, optimizer or GPU work."""
import copy
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
CAP=HERE.parent/'cold_sam_v1/private_runtime_capsule_f0_v1'
if sys.executable.lower()!=r'D:\python\python.exe'.lower():raise ValueError('Existing Dpython only')
sys.path.insert(0,str(CAP))
import runtime_common as c
import research_worker as w
from instrumented_sam_worker import install_observer
manifest,cap_sha=c.validate_capsule(CAP)
np,torch,base,FreshSAM=w.load_runtime(CAP);base.configure(2)
p=torch.load(CAP/'input_packet.pt',map_location='cpu',weights_only=True)
p['_input_sha256']=manifest['packet']['sha256']
bad=copy.deepcopy(p);bad['fit_y_z'][0,0]+=1e-4
original_log=torch.Tensor.log
original_validate=base.validate_packet
before_rng=base.tree_hash(dict(torch_cpu=torch.get_rng_state(),numpy=np.random.get_state()))
original_error=None
try:original_validate(bad)
except ValueError as error:original_error=repr(error)
trace=HERE/'NEGATIVE_GUARD_ORIGINAL_LOG_TRACE_v2.json'
original,observed,calls=install_observer(base,np,torch,c,trace)
observed_error=None
try:observed(bad)
except ValueError as error:observed_error=repr(error)
finally:base.validate_packet=original
after_rng=base.tree_hash(dict(torch_cpu=torch.get_rng_state(),numpy=np.random.get_state()))
assert original_error==observed_error=="ValueError('FIT standardized log supervision is inconsistent')"
assert torch.Tensor.log is original_log and before_rng==after_rng
assert len(calls)==1 and calls[0]['original_guard_passed'] is False
assert calls[0]['captured_guard_failure_count']==1 and calls[0]['original_log_calls_captured']==2
assert calls[0]['CPU_tensor_content_unchanged'] and calls[0]['CPU_and_numpy_RNG_unchanged']
assert calls[0]['scalar_libm_same_64eps_guard_passed'] is False
output=HERE/'NEGATIVE_GUARD_MATH_CHECK_v2.json'
if output.exists():raise FileExistsError('Preserve first negative check')
c.write(output,dict(schema='SAM_observer_guard_failure_math_check_v1',passed=True,
 observer_source_sha256=c.sha(HERE/'instrumented_sam_worker.py'),capsule_manifest_sha256=cap_sha,
 original_and_observed_same_exception=True,actual_original_two_log_ops_captured=True,
 actual_original_failure_retained=True,Tensor_log_restored_after_failure=True,
 tensor_values_not_changed_by_observer=True,RNG_unchanged=True,guard_tolerance_unchanged=True,
 test_is_private_FIT_copy_target_tamper_rejection_not_training=True,
 model_constructed=False,optimizer_updates=0,backward_calls=0,GPU_used=False,query_truth_read=False,
 trace_path=str(trace),trace_sha256=c.sha(trace)))
print(json.dumps(dict(passed=True,sha256=c.sha(output),observer_source_sha256=c.sha(HERE/'instrumented_sam_worker.py'))))
