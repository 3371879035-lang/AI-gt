from pathlib import Path
import hashlib,json
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
 a=json.loads((HERE/'ADAM_FIRST_UPDATE_AGGREGATE.json').read_text('utf-8'))
 p=json.loads((HERE/'FIT_METRIC_PROTOTYPE_AGGREGATE.json').read_text('utf-8'))
 t=json.loads((HERE/'FIT_METRIC_TEST_REPORT.json').read_text('utf-8'))
 assert t['status']=='PASS' and p['prototype_source_sha256']==t['source_sha256']==sha(HERE/'fit_metric_update.py')
 report=dict(status='DIAGNOSTICS_AND_FIT_ONLY_PROTOTYPE_COMPLETE_PENDING_ROOT_REVIEW',
  frozen_parent_source_sha256=a['source_sha256'],snapshot_sha256=a['immutable_snapshot_sha256'],
  current_diagnostic_source_files={n:sha(HERE/n) for n in ('audit_first_update.py','fit_metric_update.py','test_fit_metric_update.py','prototype_fit_only.py','package_diagnostics.py')},
  reports={n:sha(HERE/n) for n in ('ADAM_FIRST_UPDATE_AGGREGATE.json','FIT_METRIC_PROTOTYPE_AGGREGATE.json','FIT_METRIC_TEST_REPORT.json','README.md')},
  numerical_tests=dict(status=t['status'],passed=t['passed'],run=t['run']),
  prototype_status=p['status'],formal_results_read_once=len(a['formal_results_read_once']),
  rejection='B08 diagonal-Adam common cross-hidden recipe; severe actual first-batch/epoch complete-fit deterioration cannot be hidden by engineering PASS.',
  diagnosis='Function migration intact. Strong hidden covariance amplifies Adam parameter sign steps into large common branch/function changes; gradient first-order descent does not prevent finite-step actual risk explosion.',
  proposed_one_numerical_mechanism='Full-fit full-hidden covariance-metric gradient + actual complete raw-Time-risk Armijo acceptance with same function-preserving initial decoder and masks.',
  exact_controls=['cross_identity_metric_accept','cross_covariance_metric_accept','block_covariance_metric_accept'],
  query_labels_used_for_update_or_step_choice=False,rank_lr_seed_scan=False,actual_experts=13,full19_W07=False,
  new_worker_model=False,new_selection_refit_cold_load_verified=False,formal_job_or_daemon_started=False,
  scope_limit='Actual two-step selection-train-only functional diagnosis and standalone numerical prototype. Root must review before worker implementation/freeze. No generalization result from prototype.')
 (HERE/'DIAGNOSTIC_PROPOSAL.json').write_text(json.dumps(report,indent=2)+'\n','utf-8')
 print(json.dumps(report,indent=2))
if __name__=='__main__':run()
