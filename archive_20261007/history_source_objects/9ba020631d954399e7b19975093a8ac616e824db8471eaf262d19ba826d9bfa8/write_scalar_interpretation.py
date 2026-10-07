"""Evidence-limited scalar interpretation; no query truth/score recomputation."""
from datetime import datetime,timezone
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cold_sam_v1'))
import runtime_common as c
if sys.executable.lower()!=r'D:\python\python.exe'.lower():raise ValueError('Existing Dpython only')
report=c.read(HERE/'COMPLETE_SCALAR_TRACE_REVIEW.json')['report']
output=HERE/'SCALAR_TRACE_INTERPRETATION.json'
if output.exists():raise FileExistsError('Preserve first interpretation')
c.write(output,dict(schema='model_selected_SAM_scalar_trace_interpretation_v1',
 interpreted_at_utc=datetime.now(timezone.utc).isoformat(),
 complete_scalar_review_local_sha256=c.sha(HERE/'COMPLETE_SCALAR_TRACE_REVIEW.json'),
 complete_scalar_trace_remote_sha256=report['scalar_trace_file_sha256'],
 exact_1000_paired_batches=report['all1000_sampled_FIT_index_hashes_paired_exact'],
 every_step_restored_original_parameters_and_correct_graph_counts=True,
 finite_gradient_or_radius_or_count_failures_observed=False,gradient_clipping_activated_in_either_arm=False,
 observations=['Both arms used the same 1000 ordered minibatch-index digests.',
  'Raw and neighboring sampled FIT losses remained finite.',
  'rho0 original and neighboring sampled FIT losses were exactly equal at every update.',
  'SAM neighboring sampled FIT loss exceeded its original sampled FIT loss at all1000 updates.',
  'SAM actual perturbation radius remained .05 within the unchanged FP64 bound.',
  'SAM raw and second-gradient norms are lower in late-window averages than rho0, with no zero-gradient step.',
  'Both arms have smaller late sampled FIT objectives than early windows; this does not measure query generalization.'],
 mechanism_conclusion='The perturb-and-restore intervention executed as specified; no gradient, radius, optimizer-budget, minibatch-pairing or restoration fault explains the fixed negative readouts.',
 independent_decision='Stop this exact fixed cold SAM protocol under the already declared sign rule. Do not expandfolds or rescue radius/lr/seed/epochs.',
 root_readouts_as_provided=dict(SAM_minus_rho0_at500=-1.3121465856370662,
  SAM_minus_rho0_at1000=-.0025143250430801345,sign_gate_stop=True,
  root_metric_record_sha256=c.sha(HERE/'ROOT_FIXED_PAIRED_SAM_METRICS.json')),
 limitations=['Sampled FIT loss is not full FIT WMAPE or own-inner score.',
  'A lower gradient norm neither proves convergence/stationarity nor establishes flatter-loss generalization.',
  'No independent training-noise calibration or significance claim is available.',
  'The repeatedly reused own-inner fold remains development evidence.',
  'The original pre-model FIT log guard failure cause remains unknown.'],
 query_truth_read=False,local_metric_recomputed_here=False,new_optimizer_updates=0,new_backward_calls=0,
 inference_or_decoder_rerun=False,original_STATE_and_FREEZE_not_modified=True))
print('Scalar interpretation recorded; no new computation of labels/scores or model work.')
