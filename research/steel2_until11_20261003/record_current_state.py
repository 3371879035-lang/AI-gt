"""Compact honest handoff state; original rows, weights and predictions stay local."""
from pathlib import Path
from datetime import datetime, timezone
from controller import read, save, snapshot

ROOT=Path(__file__).resolve().parent

def main():
    s=snapshot()
    results=[read(p) for p in sorted((ROOT/'results').glob('*.json'))]
    state=dict(
        time=datetime.now(timezone.utc).isoformat(),
        root=str(ROOT), authorization_until_beijing='2026-10-03 11:00',
        execution_counts=s['counts'], controller_verified_alive=s['controller_alive'],
        reviewed_completed_jobs=s['reviewed_count'], completed_result_count=len(results),
        first_completed_30='15 mechanism/control configurations x two reused development folds; not 30 independent discoveries',
        first_30_diagnosis='No full predictor exceeded its same-fold W07 reference. Mechanism controls separated weak fits, genuine inference and generalization failures; no failed recipe seed sweep.',
        current_depth='B05 five-arm full subset function, B06 compressed common hidden decoder, and B07 four-arm staged frozen-rate supervision all completed and reviewed. Current sources rejected. Function-preserving multi-exponential hidden decoder and a distinct supervision boundary are being diagnosed/implemented, not yet formal training.',
        new_mechanism_limit='B06 drops old exp/median heads but its compressed physical-linear representation already fits worse. B07 reuses the complete B05 body function while changing the supervision boundary. Both use13 lawful stored Time experts, not all19 W07. Iron deployment is unchanged; optimizer guard is a first-order condition, not guaranteed predictive gain.',
        cloud_task_created=False, cloud_cancelled_by_user=True, gpu_used=False,
        local_only=True, official_evaluation_not_performed=True,
        official_receipts_used_for_fitting_calibration_reward=False,
        outer_labels_used_for_epoch_or_control_choice=False,
        development_partition_reused=True, other_AI_processes_modified=False,
        feedback_read_by='current Codex',
        automated_hypothesis_generation=False,
        scheduler_scope='Resource allocation, causal branch ancestry, rejected recipe exclusion and chronological prefix replay; not full Dream-RSI/RRSI paper reproduction',
        supervision_automation='2-10-3-11', check_interval_minutes=30,
        publication_branch='codex/steel2-until11-20261003',
        result_aggregates=[dict(job=r['job_id'],same_fold_parent_delta=r['score_delta_vs_same_local_parent'],
            metrics=r['metrics'],selected_settings=r['selected_settings'],seconds=r['seconds'],
            source_hash=r['source_hash']) for r in results])
    save(ROOT/'CURRENT_STATE.json',state)
    print({k:state[k] for k in ('execution_counts','controller_verified_alive','reviewed_completed_jobs')})

if __name__=='__main__': main()
