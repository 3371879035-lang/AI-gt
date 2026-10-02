"""Freeze audit/diagnostic interpretation, not a candidate or queue."""
from pathlib import Path
import json,hashlib
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bind(name):return dict(path=str(HERE/name),sha256=sha(HERE/name))

a=json.loads((HERE/'HISTORY_AUDIT.json').read_text('utf-8'))
d=json.loads((HERE/'CONVEX_GAP_DIAGNOSTIC.json').read_text('utf-8'))
t=json.loads((HERE/'DIAGNOSTIC_TESTS.json').read_text('utf-8'))
e212=[r for r in a['records'] if r.get('job_id','').startswith('E212_')]
e251=[r for r in a['records'] if r.get('job_id','').startswith('E251_')]
e250=[r for r in a['records'] if r.get('job_id','').startswith('E250_')]
paired=[]
for row in e251:
    fold=row['job_id'].split('__')[-1];inter=next(r for r in e250 if r['job_id'].endswith('__'+fold))
    paired.append(dict(fold=fold,additive_fit_Time_MAE=row['fit_metrics']['mae'][1],additive_inner_Time_MAE=row['inner_metrics']['mae'][1],additive_outer_Time_MAE=row['outer_metrics']['mae'][1],
      interaction_fit_Time_MAE=inter['fit_metrics']['mae'][1],interaction_inner_Time_MAE=inter['inner_metrics']['mae'][1],interaction_outer_Time_MAE=inter['outer_metrics']['mae'][1],
      interaction_score_gain=float(inter['outer_metrics']['score']-row['outer_metrics']['score']),
      interpretation='Same-origin pair/triple interactions improve fit and inner and historical outer. This is adverse evidence for the tested additive restriction; optimizer/readout convergence was not independently certified.'))
r=dict(status='STOP_NO_SUPPORTED_NEW_ADDITIVE_CANDIDATE',sources=[bind(n) for n in ('audit_additive.py','diagnose_convex_gap.py','test_convex_gap.py','finalize_review.py')],
  evidence=[bind(n) for n in ('HISTORY_AUDIT.json','CONVEX_GAP_DIAGNOSTIC.json','DIAGNOSTIC_TESTS.json','LP_FIRST_FAILURE.json')],
  personally_read_graphs=len(a['sources']),completed_historical_records=len(a['records']),E251_vs_E250=paired,
  old_E212_refit_risks=[dict(job_id=v['job_id'],fit_Time_MAE=v['fit_metrics']['mae'][1],fit_Time_WMAPE=v['fit_metrics']['wmape_time'],inner_Time_MAE=v['inner_metrics']['mae'][1],
    result_binding=v['result'],stage='old refit rows, NOT matched to new current selection-fit certificate') for v in e212],
  certificates=d['certificates'],diagnostic_seconds=d['seconds'],tests_passed=t['tests'],
  precise_result=[
    'E251 already implements target-specific learned additive field functions. E212 already retains an explicit raw linear response path. Repeating NAM or adding that bypass is not new.',
    'Exact physical-LAD elimination of a low-complexity independently adaptive field basis with accepted actual-risk basis steps was not found in the audited sources. This is an optimization boundary gap, not evidence it will generalize.',
    'The fit-only certificate solves a fixed E212 feature-space convex real-coefficient LAD problem. It does NOT optimize learned internal bases globally, prove an unrestricted additive lower bound, or establish irreducible noise.',
    'Certificates use the exact old torch32 raw/RBF feature rules but solve/accumulate the readout in float64. Huge coefficient norms (~1e8) make the old float32 serving arithmetic unstable. This ideal-readout certificate cannot be silently presented as an old executable checkpoint reproduction.',
    'LAPACK machine-precision numerical-zero rank threshold only; no target-chosen rank or new coefficient penalty. Full-fit design reconstruction <2.6e-14 and original-design normalized prediction backmapping <9.5e-8. LP primal/dual/constraint/stationarity checks stored.',
    'Half-fit honest evaluation is contained in current selection-fit; 550-551 train/eval rows per half. It is small and the two historical dev worlds overlap, so it is not independent replication or an official result.',
    'Fixed nonlinear additive exact-LAD OOF risk is worse than same-solver rawlinear in both worlds. Strong fit improvement in each half alongside weak held-out behavior is overfitting/conditioning evidence, not a useful residual or learned additive candidate.',
    'Old E212 target-specific selection-stage raw fit risk is unavailable: curves record a joint weighted minibatch objective. Old refit train MAEs and new selection-fit certificate have different fit boundaries. No matched optimizer-gap number is invented.',
    'No evidence currently separates a beneficial adaptive-basis optimization effect from old additive-function failure sufficiently to justify the proposed pair. Stop implementation now; do not choose new basis, complexity or regularization from held-out outcomes.'],
  unresolved=['The expressive capacity of ALL possible learned per-field functions is not decided.','A exact converged-head versus end-to-end optimizer gap at identical old selection-fit parameters has not been measured; old selection checkpoint was not serialized.'],
  next_model=None,alternative_structural_proposal=None,alternative_reason='No causally supported independent restriction remains justified by this bounded audit; do not invent a replacement merely to keep a line open.',
  scope=dict(writes='This independent_additive directory only',threads=1,root_inner_query_labels_read=False,root_outer_labels_read=False,fit_only_half_CV=True,outer_labels_used_for_fit=False,official_receipts_used=False,external_data_or_weights=False),
  candidate_source_ready=False,candidate_tests_passed=False,actual_worker_selection_refit_smoke=False,cold_load_tested=False,formal_training_started=False,frozen_or_queued=False)
(HERE/'ADDITIVE_STOP_REVIEW.json').write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
print(json.dumps(dict(status=r['status'],report=str(HERE/'ADDITIVE_STOP_REVIEW.json'),sha256=sha(HERE/'ADDITIVE_STOP_REVIEW.json'),bindings=len(r['sources'])+len(r['evidence'])),ensure_ascii=False))
