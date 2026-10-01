"""Refresh aggregate evidence and an accurate operational state; no ranking fiction."""
from pathlib import Path
from datetime import datetime,timezone
from collections import defaultdict
import json
from controller import snapshot,save
ROOT=Path(__file__).resolve().parent
def refresh():
    rows=[json.loads(p.read_text('utf-8')) for p in sorted((ROOT/'results').glob('*.json'))]
    groups=defaultdict(list)
    for v in rows:groups[v['experiment_id']].append(v)
    summaries=[]
    for key,values in groups.items():
        summaries.append(dict(experiment_id=key,completed_folds=len(values),
          mean_score_delta_vs_matched_local_W07=sum(v['score_delta_vs_same_local_parent'] for v in values)/len(values),
          fold_deltas=[dict(fold=v['fold'],score_delta=v['score_delta_vs_same_local_parent'],
             iron_delta=50*(v['parent_metrics']['wmape_iron']-v['metrics']['wmape_iron']),
             time_delta=50*(v['parent_metrics']['wmape_time']-v['metrics']['wmape_time']),selected_settings={k:z for k,z in v['selected_settings'].items() if k not in ('cdf_edges','cdf_log_prior')}) for v in values]))
    summaries.sort(key=lambda v:v['mean_score_delta_vs_matched_local_W07'],reverse=True)
    initial=[v for v in rows if v['module'] in ('ensemble_models.py','retrieval_models.py','local_polynomial.py','edge_function_models.py','gaussian_models.py')]
    save(ROOT/'LOCAL_RESULTS_SUMMARY.json',dict(time=datetime.now(timezone.utc).isoformat(),LOCAL_ONLY=True,
      configuration_by_fold_runs=len(rows),initial42_completed=len(initial)==42,
      initial42_all_below_matched_W07=len(initial)==42 and all(v['score_delta_vs_same_local_parent']<0 for v in initial),
      official_score_used=False,independent_final_holdout=False,summaries=summaries))
    s=snapshot();c=s['counts'];tests=json.loads((ROOT/'TEST_REPORT.json').read_text('utf-8'))['tests_passed']
    (ROOT/'CURRENT_STATE.md').write_text(f'''# October 2 current verified state

Last verified UTC: {s['time']} (Beijing UTC+8).

- Completed this session: {c['completed']} configuration-by-fold runs, {c['failed']} failed. These are reused development folds, not independent worlds.
- Current executor: {c['running']} running, {c['queued']} queued, controller verified alive={s['controller_alive']}.
- First42 new runs: all below matching fit-local W07. REVIEW_01/02/03 explains the negatives and changed mechanisms.
- Warm member-learning batch: all9 completed. Corrected pooled control deltas +.001645/0/+.003939 point; separate-member supervision has mixed tiny results. This is weak local evidence, not a new official gain or a proven submission candidate. REVIEW_04 describes the plateau.
- Relation-context batch: all9 completed, all below W07. Pair values improve their geometry-only control across3 folds, and jointPC improves same-checkpoint K0 across3 folds. These mechanism gains do not offset their final W07 loss. REVIEW_05 binds curves and exact results.
- Batch6 all12 completed and reviewed in REVIEW_06: input reconstruction improves about67-68 percent, but pretraining beats its frozen random encoder control on only1/3 folds. All12 remain below W07. Freezing the encoder reduces residual-driven overfitting, but is not a new winning predictor. Diagonal metric and temperatures are still trainable; "frozen geometry" wording refers only to the encoder (ENCODER_FREEZE_CLARIFICATION).
- Batch7 all12 completed and reviewed in REVIEW_07. Absolute per-relation loss loses to pooled control on3/3 folds; train94.73-94.85/query94.32-94.66 also indicates a large representation gap. JointPC improves K0 on3/3 but remains below W07. Residual-pair deltas-.007029/+.005503/-.018812 are mixed, not a robust new candidate.
- Batch8 all12 completed, reviewed in REVIEW_08. ConditionalCDF field Attention deltas-.007202/+.000853/-.012232, not a stable W07 gain. DirectCDF fits96.57-97.00 but query95.35-95.48; residual models select very early epochs, with later fit improvements hurting inner validation. No histogram-bin/seed sweep follows.
- Batch9 tests parameter-neighborhood minimax learning on direct field Attention and fit-local warm experts, plus a separate posterior-relevance statistical origin on explicit global interactions. Same-backbone Adam and additive-relevance controls isolate the changes. E235 compares exact historical E217 max80/lr.0003/folds/seed/manifests. These18 frozen jobs have unknown effectiveness until actual outcomes; previous polynomial failures remain negative evidence.
- {tests} focused engineering tests passed cumulatively before respective freezes. Latest10 check two-pass minimax updates, exact parameter restoration on faults, frozen parameters, query population/label isolation, epoch0 warm selection, fit-local posterior reconstruction, nominal interactions and bitwise save/load. Two earlier PC tests caught unsupported second derivatives; fixed before research training. Engineering success is not scientific gain.
- The owned idle controller was reloaded for projected peak-memory admission. No foreign process was signalled, no old directory or Git index/HEAD was modified. Live controller identity is stored in controller.json; do not rely on obsolete PID2840.
- Half-hour supervision: automation `2-22`. At22:00 hand over actual evidence/candidate packages; start no new training after22:00, finish active own tasks, then delete this automation. No competition upload is automatic.
- Official screenshot96.5134 is only archived; its exact artifact association remains unresolved here. It is not a local parent, calibration, training or policy reward input.
- Source and aggregate evidence branch: codex/steel2-until22-20261002. Raw data, row-level labels/predictions and weight packages are excluded.

Records: REVIEW_01/02/03/04/05/06/07/08, BATCH_01/02/03/04/05/06/07/08/09_PROPOSAL, NEXT_PROPOSAL, LOCAL_RESULTS_SUMMARY, INPUT_AUDIT, POLICY_STATE. Limited observed-node replay is scheduling evidence, not a full Dream-RSI/RRSI simulator.
''','utf-8')
    print(json.dumps(dict(counts=c,controller_alive=s['controller_alive'],source_only_publication=True)))
if __name__=='__main__':refresh()
