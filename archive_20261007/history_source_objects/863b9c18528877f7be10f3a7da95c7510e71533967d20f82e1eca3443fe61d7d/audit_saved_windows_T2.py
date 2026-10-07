"""Fresh process replay of the newly cold-fitted exact-scope T2 foundation.

Inference only, CPU1 below normal. No query labels, training or old weights.
Each CLI invocation audits one already completed fold and preserves its receipts.
"""
import argparse,json,hashlib,time,datetime
from pathlib import Path
import windows_t2_runner as wrapper
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser();parser.add_argument('--fold',required=True,choices=['0','1','2'])
args=parser.parse_args();fold=int(args.fold)
run=ROOT/'cold_t2_windows_run_v1';directory=run/f'fold{fold}'
audit=ROOT/'cold_t2_windows_saved_audit_v1'/f'fold{fold}';audit.mkdir(parents=True,exist_ok=False)
wrapper.write(audit/'PROCESS_OWNER.json',dict(**wrapper.process_identity(),source_sha256=sha(Path(__file__))))
start=time.monotonic()
try:
 freeze=wrapper.read(ROOT/'WINDOWS_COLD_CONTROL_FREEZE.json');limits=wrapper.restrict_cpu(freeze['cpu_core'])
 contract,_=wrapper.verify(ROOT/'cold_source_capsule',ROOT/'WINDOWS_T2_CONTRACT.json')
 private=directory/'private_capsule';bound=wrapper.read(private/'trained'/f'fold{fold}'/'TRAINED_SCOPE.json')
 completion=wrapper.read(directory/'COMPLETED.json')
 assert completion['actual_adamw_updates']==11280
 assert bound['required_scope']==contract['exact_roles'][fold]
 assert bound['FIT_packet_sha256']==sha(private/f'fold{fold}'/'FIT.npz')
 models=private/'trained'/f'fold{fold}'/'models'
 assert bound['model_manifest_sha256']==sha(models/'ARTIFACT_MANIFEST.json')
 output=private/'trained'/f'fold{fold}'/'QUERY_T2_PREDICTIONS.npz'
 old_output_sha=sha(output);old_report_sha=sha(private/'trained'/f'fold{fold}'/'REPLAY_REPORT.json')
 import numpy as np
 # Load only the prior saved prediction for equality before installing strict
 # readers. It is a model output, not supervision or a fitting input.
 with np.load(output,allow_pickle=False) as file:
  old_ids=file['query_ids'].copy();old_prediction=file['T2'].copy()
 entry=wrapper.imported_entry()
 stage=wrapper.install_data_and_thread_guards(entry,private,str(fold));stage['value']='replay'
 ids,query=entry.query_frame(private/f'fold{fold}')
 runtime=entry.module('_exact_cold_t2_runtime',private/'source/canonical/runtime.py')
 from threadpoolctl import threadpool_limits
 with threadpool_limits(limits=1):prediction=runtime.predict_frame(query,models=models)
 assert np.array_equal(ids,old_ids) and np.array_equal(prediction,old_prediction)
 assert stage['actual_adamw_updates']==0
 assert sha(output)==old_output_sha and sha(private/'trained'/f'fold{fold}'/'REPLAY_REPORT.json')==old_report_sha
 wrapper.write(audit/'AUDIT_COMPLETED.json',dict(passed=True,fold=fold,limits=limits,
  exact_scope=bound['required_scope'],model_manifest_sha256=sha(models/'ARTIFACT_MANIFEST.json'),
  prediction_sha256=old_output_sha,fresh_process_saved_prediction_exact=True,
  source_sha256=sha(Path(__file__)),query_truth_physically_absent=True,
  actual_optimizer_updates=0,original_artifacts_and_receipts_unchanged=True,
  old_weights_used=False,W07_C063_strong_control=False,elapsed_seconds=time.monotonic()-start))
 print(json.dumps(dict(fold=fold,passed=True,fresh_process_exact=True,optimizer_updates=0)))
except Exception:
 import traceback
 wrapper.write(audit/'AUDIT_FAILED.json',dict(traceback=traceback.format_exc(),model_quality_failure=False));raise
