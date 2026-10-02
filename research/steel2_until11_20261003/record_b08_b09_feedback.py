"""Root causal review; aggregate evidence only, no row-level inference."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib
from controller import read,save

ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    diag=ROOT/'line_history/exp_diagnostics'
    proposal=read(diag/'DIAGNOSTIC_PROPOSAL.json')
    for n,h in proposal['current_diagnostic_source_files'].items():assert sha(diag/n)==h
    for n,h in proposal['reports'].items():assert sha(diag/n)==h
    prototype=read(diag/'FIT_METRIC_PROTOTYPE_AGGREGATE.json');compact=[]
    for r in prototype['actual_fit_only_two_step_controls']:
        assert r['only_selection_train_labels'] and not r['query_labels_used']
        assert all(s['accepted'] and s['actual_parameter_movement_L2']>0 for s in r['steps'])
        assert all(s['raw_fit_after']<=s['raw_fit_before']+1e-13 for s in r['steps'])
        compact.append(dict(fold=r['fold'],arm=r['arm'],initial_fit_risk=r['initial_fit_Time_WMAPE'],
            final_fit_risk=r['steps'][-1]['raw_fit_after'],trial_counts=[len(s['trials']) for s in r['steps']]))
    replay_path=ROOT/'line_parent_audit/FULL_PARENT_REPLAY.json';replay=read(replay_path)
    assert replay['status']=='PASS' and not replay['query_labels_loaded'] and not replay['deployment_weights_loaded']
    assert not replay['thirteen_weights_normalized']
    assert sha(ROOT/'line_parent_audit/replay_full_parent.py')==replay['script_sha256']
    assert all(r['baseline_from_x'] and r['parent_used_only_for_final_comparison'] and r['calibration_fit_exact_match'] for r in replay['results'])
    assert all(max(r['full_query_max_abs_delta_by_target'])==0 for r in replay['results'])
    full19_proposal=read(ROOT/'proposals/B10_full19_covariance.json',{})
    full19_status='all six formal jobs completed and reviewed; current in-fit readout recipe rejected; no new suitable candidate' if (ROOT/'reviews/full19_covariance_readout_two_fold.json').exists() else ('independently frozen for six formal jobs; execution state is recorded separately' if full19_proposal else 'implementation and engineering gates in progress, not formally frozen or queued')
    review=dict(created_at=datetime.now(timezone.utc).isoformat(),reviewer='current Codex root',
        completed_jobs_reviewed=68,valid_scope='same-fold local parents and exact mechanism controls on reused development folds',
        result_curve_evidence={n:sha(ROOT/'reviews'/n) for n in ('EXP_DEPTH_EVIDENCE.json','INNOV_DEPTH_EVIDENCE.json')},
        decisions=['reject B08 diagonal-Adam common-exp recipe','reject B09 OOF-innovation auxiliary recipe'],
        numerical_diagnosis='Complete function migration remains correct. Correlated full hidden coordinates amplify finite Adam steps; complete raw-fit risk explodes before any generalization interpretation.',
        prototype=compact,prototype_has_query_generalization_evidence=False,
        empirical_metric_is_exact_Fisher_or_output_Jacobian=False,
        diagnostic_report_bindings={n:sha(diag/n) for n in proposal['reports']},
        restored_full_parent=dict(report_sha256=sha(replay_path),query_rows=sum(r['query_count'] for r in replay['results']),
            actual_members=19,fixed_actual_baseline_weight=.35,maximum_error=0,
            calibration='Recorded fit-only nested OOF constants reused, not recomputed in the replay',
            function_from_X=True,proof_of_predictive_improvement=False),
        next_work=[dict(direction='full19 common multi-exponential hidden decoder with fit covariance-metric and actual-risk acceptance',
            status=full19_status,source_hash=full19_proposal.get('source_hash'),
            controls=['frozen complete W07 function','block-diagonal hidden','cross-hidden'],
            limitation='Exact original coefficients and actual baseline module; fit descent alone never authorizes candidate'),
            dict(direction='conditional support-label learning history audit',status='completed; requested candidate mechanisms already implemented and actually trained in history; no repeated proposal',
            report_sha256=sha(ROOT/'line_mechanism/context_reset/CONTEXT_HISTORY_AUDIT.json'),
            verified_source_and_result_bindings=149,
            stop_rule='Do not rename/repeat completed V18/axial/whole-support mechanisms; no claim of exhausting all contextual algorithms')],
        candidate_created=False,official_score_used_for_fit_calibration_reward=False,
        other_AI_processes_or_files_modified=False)
    save(ROOT/'reviews/B08_B09_ROOT_REVIEW.json',review)
    plan=read(ROOT/'RESEARCH_PLAN.json')
    plan.update(current_structural_depth='All74 formal jobs through B10 completed and reviewed; current B08/B09/B10 recipes rejected. Numerical stabilization and complete parent restoration are verified, but no learned outer improvement.',
        B08_feedback='Function migration intact, but actual Adam first batch explodes whole fit risk due correlated coordinate amplification. Full-fit covariance-metric plus actual complete raw-risk acceptance passed a two-step fit-only prototype; no query gain yet.',
        B09_feedback='Joint OOF innovation transfers no useful gain against detached/Time-only; detached bitwise equal. Innovation is weakly learned, direct Iron gradients nearly orthogonal, dev1 epoch0 preexisting function. Retire recipe without weight/seed/lr scans.',
        next_causal_hypothesis='Diagnose actual in-fit versus current-fit row-excluding parent functions/residual distributions, bind actual prior19 OOF-supervised and capacity-matched methods before another information-boundary model. Current status is fit-only audit/diagnosis, not a new frozen model. Context history audit completed with149 hash bindings: equivalents already trained, no repeat proposal.',
        B10_feedback='Raw-fit risk now descends without explosions, but block outer deltas -0.00908996/-0.00651789 and cross -0.01675943/epoch0 equality provide no generalizing gain. Early inner selection and later divergence separate numerical learning from statistical improvement; no penalty/seed/step sweep.',
        full_parent_replay='1929 lawful selection/refit query predictions exactly match both targets; actual X-to-prediction baseline. Recorded fit-only OOF shift reused, not recomputed. Counts/function equality do not prove useful new representation.')
    save(ROOT/'RESEARCH_PLAN.json',plan)
    print(dict(root_review='B08_B09_ROOT_REVIEW.json',reviewed=68,prototype_controls=len(compact),
        full_parent_query_rows=review['restored_full_parent']['query_rows'],new_formal_jobs=0))

if __name__=='__main__':main()
