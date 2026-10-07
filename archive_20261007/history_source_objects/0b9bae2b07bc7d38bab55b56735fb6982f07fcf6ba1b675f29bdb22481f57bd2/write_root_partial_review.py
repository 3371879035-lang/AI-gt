"""Record root's personally read current curves without changing model policy."""
import hashlib,json,datetime,importlib.util
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
helper=ROOT/'completed_curve_review.py'
assert sha(helper)=='02b288d15e184328720c5044df56415861792139a62b6c29dd4cf9f68a5ac0a3'
spec=importlib.util.spec_from_file_location('root_partial_curve_reader',helper)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
review=module.run_review()
traces=sorted((ROOT/'reviews/completed_diagnostics').glob('*.json'),key=lambda p:p.stat().st_mtime)
assert traces
trace=json.loads(traces[-1].read_bytes())
all_rows=trace['completed_trace_summaries']
assert all(r['all_gradients_finite'] and r['recorded_parameter_hash_changed'] for r in all_rows)
record=dict(reviewed_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 root_personally_read_actual_completed_checkpoint_curves=True,
 completed_segment_reviews=review['completed_segment_reviews'],
 evidence_paths=dict(curve_helper_sha256=sha(helper),trace_summary=str(traces[-1]),
                     trace_summary_sha256=sha(traces[-1]),freeze_sha256=sha(ROOT/'FREEZE.json')),
 actual_complete_trace_segments=len(all_rows),trace_rebuilt_or_optimizer_steps_repeated=False,
 observations=[
 'All nine from-scratch chains have completed the first6000 update segment. Later12000 segments are only partial at this review.',
 'The three direct Transformer curves and two energy families show FIT/own-inner separation after early500 completed points.',
 'Late6000 and12000 points can partially recover from2000 but remain below earlier500 own-inner points; more updates alone have not established an improvement.',
 'Matched gap/IFT versus direct effects vary by fold and checkpoint. Same parameter allocation does not equal same active capacity.',
 'All sampled gradients remained finite and actual parameter digests changed. Full actual trace summaries include real solver residuals; saved-state replay audit is still pending.'
 ],
 unique_root_cause_proven=False,whole_model_class_sufficiently_trained_claimed=False,
 exact_training_noise_floor_claimed=False,development_folds_reused=True,
 cold_T2_parent_foundation_training_separate=True,matched_W07_C063_strong_control_complete=False,
 independent_saved_state_audit_complete=False,official_gain_or_submission_candidate_claimed=False,
 root_did_not_edit_training_source_policy_rewards_or_selected_checkpoints=True,
 ongoing_training_should_not_restart=True)
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
path=ROOT/'reviews'/('ROOT_PARTIAL_CURVE_REVIEW_'+stamp+'.json')
path.write_bytes((json.dumps(record,ensure_ascii=False,indent=2)+'\n').encode())
print(json.dumps(dict(path=str(path),completed_segments=len(review['completed_segment_reviews']),
 full_family_batch_complete=False,audit_pending=True,source_policy_unchanged=True)))
