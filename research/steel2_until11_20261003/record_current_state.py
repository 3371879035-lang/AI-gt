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
        current_depth='All80 formal jobs through B11 completed and reviewed. B08/B09/B10 recipes rejected. B11 paired19 semantic branch-log-shift fits with real risk descent; in-fit both folds select0, OOF dev0 selects1 with outer delta -0.0008086233905 and dev1 selects0. Strict row-excluding teacher supervision alone provides no generalizing benefit in this recipe; reject without seed/lr/step/penalty scans. Conditional-signal diagnostics contained entirely in current fit and an exact teacher-world serving-graph historical audit are in progress; no new formal training or candidate. Teacher-size and self-inclusion gaps are still causally confounded. Old full19 OOF gating and context mechanisms were actually covered, not new proposals.',
        new_mechanism_limit='B08 and B09 each use13 lawful stored experts, not full19 W07. Restored full19 replay retains19 original coefficients, actual X-to-prediction baseline weight0.35, and recorded lawful fit-only calibration constants; those constants were not recomputed in this replay. Prototype fit descent is not generalization gain. Auxiliary innovation failure is not proof that every input-conditioning mechanism fails. Engineering tests never certify official benefit or organizer acceptance.',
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
