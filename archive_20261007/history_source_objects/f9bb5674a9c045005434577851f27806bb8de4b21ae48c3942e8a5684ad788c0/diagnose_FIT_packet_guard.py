"""Zero model/update read of the exact lawful packet guard, retaining failure."""
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
from remote import run
import runtime_common as c
if sys.executable.lower()!=r'D:\python\python.exe'.lower():raise ValueError('Existing Dpython only')
script='''import json,sys,math,ctypes,os
from pathlib import Path
root=Path('/home/ubuntu/ai_gt_gpu_20261003/cold_sam_f0_v1')
sys.path.insert(0,str(root/'capsule'))
import runtime_common as c
manifest,cap=c.validate_capsule(root/'capsule')
output=root/'FIT_PACKET_GUARD_DIAGNOSTIC_v1.json'
if output.exists():raise FileExistsError('Preserve first numerical diagnostic')
c.write(root/'FIT_PACKET_GUARD_DIAGNOSTIC_v1_PID.json',dict(own_identity=c.own_identity(),
 capsule_manifest_sha256=cap,packet_sha256=manifest['packet']['sha256'],
 model_constructed=False,optimizer_updates=0,backward_calls=0,query_truth_read=False))
import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1)
p=torch.load(root/'capsule/input_packet.pt',map_location='cpu',weights_only=True)
physical=p['fit_y_physical'];z=p['fit_y_z'];mean=p['target_mean'];std=p['target_std']
records=[]
for k in range(8):
 log=physical.log();rebuilt=(log-mean)/std
 envelope=64*torch.finfo(torch.float64).eps*(1+mean.abs()+log.abs())/std
 delta=(rebuilt-z).abs();bad=delta>envelope
 records.append(dict(repetition=k,finite=bool(torch.isfinite(delta).all()),
  failed_entries=int(bad.sum()),maximum_absolute_standardized_delta=float(delta.max()),
  maximum_delta_to_envelope=float((delta/envelope).max()),
  log_digest=c.sha(root/'capsule/input_packet.pt'),guard_passed=bool((~bad).all())))
scalar=torch.tensor([[math.log(float(v)) for v in row] for row in physical],dtype=torch.float64)
scalar_delta=(((scalar-mean)/std)-z).abs()
scalar_envelope=64*torch.finfo(torch.float64).eps*(1+mean.abs()+scalar.abs())/std
libm=ctypes.CDLL(None)
rounding=int(libm.fegetround()) if hasattr(libm,'fegetround') else None
result=dict(schema='FIT_packet_guard_zero_update_diagnostic_v1',capsule_manifest_sha256=cap,
 packet_sha256=manifest['packet']['sha256'],source_hashes=manifest['source_hashes'],
 repeats=records,scalar_libm_guard_passed=bool((scalar_delta<=scalar_envelope).all()),
 scalar_libm_maximum_delta_to_envelope=float((scalar_delta/scalar_envelope).max()),
 torch_log_vs_scalar_libm_maximum_absolute_delta=float((physical.log()-scalar).abs().max()),
 floating_point_rounding_mode=rounding,torch_version=torch.__version__,torch_threads=torch.get_num_threads(),
 CPU_capability=torch.backends.cpu.get_cpu_capability(),model_constructed=False,optimizer_updates=0,
 backward_calls=0,GPU_context_created=False,query_truth_read=False,
 original_failure_preserved=True,no_research_restart=True)
c.write(output,result)
print(json.dumps(dict(receipt=result,sha256=c.sha(output),path=str(output))))
'''
record=c.read(HERE/'STATE.json')['receipts']['FAILED.json']
failure_log=c.read(HERE/'SAM_CHILD_START_FAILURE_LOG.json')
accounting=dict(schema='cold_sam_failed_child_source_order_accounting_v1',
 original_controller_failure_sha256=record['sha256'],original_failure_receipt_modified=False,
 traceback_log_sha256=failure_log['sha256'],worker_source_sha256=c.sha(HERE/'research_worker.py'),
 packet_guard_before_model_construction=True,exception_stage='run:142 packet -> packet:44 validate_packet -> source_engine:187',
 SAM_model_constructed=False,SAM_actual_AdamW_updates=0,SAM_actual_backward_calls=0,
 rho0_verified_AdamW_updates=1000,rho0_verified_backward_calls=2000,rho0_saved_audits_passed=3,
 total_actual_research_AdamW_updates=1000,total_actual_research_backward_calls=2000,
 no_query_metric_read=True,no_model_negative_result=True,no_retry=True)
c.write(HERE/'FAILED_PAIR_ACTUAL_UPDATE_ACCOUNTING.json',accounting)
wrapper=json.loads(run('/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python -X utf8 -B -',script,timeout=60).decode('utf-8'))
c.write(HERE/'FIT_PACKET_GUARD_DIAGNOSTIC_REMOTE_v1.json',wrapper)
print(json.dumps(wrapper['receipt'],ensure_ascii=False,indent=2))
