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
    reviewed=len(json.loads((ROOT/'reviewed_jobs.json').read_text('utf-8')))
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf-8'))
    (ROOT/'CURRENT_STATE.md').write_text(f'''# October 2 current verified state

Last verified UTC: {s['time']} (Beijing UTC+8).

- Completed this session: {c['completed']} configuration-by-fold runs, {c['failed']} failed. These are reused development folds, not independent worlds.
- Current executor: {c['running']} running, {c['queued']} queued, controller verified alive={s['controller_alive']}.
- Results reviewed: {reviewed}. Any completed result beyond this ledger awaits the next bounded feedback check.
- First42 new runs: all below matching fit-local W07. REVIEW_01/02/03 explains the negatives and changed mechanisms.
- Warm member-learning batch: all9 completed. Corrected pooled control deltas +.001645/0/+.003939 point; separate-member supervision has mixed tiny results. This is weak local evidence, not a new official gain or a proven submission candidate. REVIEW_04 describes the plateau.
- Relation-context batch: all9 completed, all below W07. Pair values improve their geometry-only control across3 folds, and jointPC improves same-checkpoint K0 across3 folds. These mechanism gains do not offset their final W07 loss. REVIEW_05 binds curves and exact results.
- Batch6 all12 completed and reviewed in REVIEW_06: input reconstruction improves about67-68 percent, but pretraining beats its frozen random encoder control on only1/3 folds. All12 remain below W07. Freezing the encoder reduces residual-driven overfitting, but is not a new winning predictor. Diagonal metric and temperatures are still trainable; "frozen geometry" wording refers only to the encoder (ENCODER_FREEZE_CLARIFICATION).
- Batch7 all12 completed and reviewed in REVIEW_07. Absolute per-relation loss loses to pooled control on3/3 folds; train94.73-94.85/query94.32-94.66 also indicates a large representation gap. JointPC improves K0 on3/3 but remains below W07. Residual-pair deltas-.007029/+.005503/-.018812 are mixed, not a robust new candidate.
- Batch8 all12 completed, reviewed in REVIEW_08. ConditionalCDF field Attention deltas-.007202/+.000853/-.012232, not a stable W07 gain. DirectCDF fits96.57-97.00 but query95.35-95.48; residual models select very early epochs, with later fit improvements hurting inner validation. No histogram-bin/seed sweep follows.
- Batch9 all18 completed and reviewed in REVIEW_09. Direct SAM vs Adam is mixed and all direct predictors remain below W07. Warm SAM gives +.001803/+.000364/+.004461 local points, only +.000158/+.000364/+.000521 above matched historical pooled refinement: tiny unconfirmed evidence, not a breakthrough. Sparse relevance interaction residual loses3/3; polynomial pruning is retired.
- Batch10 all15 completed and reviewed in REVIEW_10. Learned partitions beat fixed routing across3 folds but all remain below W07. Partition Attention loses the simpler representation across3 folds. PC energy falls across3 folds while K3 only beats K0 on1/3 direct and1/3 residual folds: energy agreement is not target accuracy. No K/depth/seed sweep follows.
- Batch11 all18 completed and reviewed in REVIEW_11. Fit-label-clamped objectives improve matching direct free controls on2/3 folds, but all12 direct models remain below W07, with train96.32-96.93/query95.45-95.70. Warm hidden corrections select0/0/1 or0/0/2 epochs and are effectively parent identity. Wrong-pair energy separation and decreasing PC energy are not adequate predictive signal; no phase-weight/K/seed tuning follows. Query labels never enter energy or clamped inference.
- Batch12 all15 completed and reviewed in REVIEW_12. Smooth pair/triple factors beat additive-only by1.35-1.69 points and declared Time schema beats all-field tensor representation on3/3 folds, but all12 structural models still lose W07. Target-schema train96.76-96.96/query95.65-95.66 has a substantial gap. Warm SAM new training-order confirmation gives-.011363/+.002072/-.016770: earlier tiny positives are unstable and must not be called robust by cherry-picking the original seed.
- Batch13 all12 completed, reviewed in REVIEW_13A/13B. Interaction GP loses W07 by-.330347/-.282867/-.337880 while beating additive-only by+1.590884/+1.625144/+1.795873 points. Both targets still lose the local parent. Time schema beats all fields by+.045231/+.017437/+.025582; log link improves identity by+.071217/+.072374/+.115851 but still loses W07 by-.259130/-.210493/-.222029. All-field target-stage optimizers hit45 iterations; only log Time dev2 selection/refit converges, other log fits hit the cap. Fit marginal-likelihood evaluations are optimization evidence, not validation accuracy. Uncentered covariance products mix lower-order effects; no physical-order discovery is claimed.
- Batch14 implements the previously conditional proposal: fit-reference-centered normalized marginal covariance, with separately less-smooth Matern3/2 numerical-field priors. Four mechanisms/controls,12 runs tested then frozen. Centered RBF/additive contrasts interaction composition; centered RBF/Matern contrasts smoothness; centered/uncentered Matern contrasts centering plus fit variance normalization. E258 supplies the same-fold historical log-RBF comparison. Reference center, normalization and derivatives depend only on current fit; refit rebuilds them. Marginal centering is not orthogonal ANOVA under correlated inputs. This is actual source/representation work, not an iteration/seed sweep; effectiveness unknown until reviewed.
- REVIEW_14A inspects only first2 centered-RBF folds: W07 deltas-.328034/-.282534 and historical uncentered log-RBF contrast-.068904/-.072041. Both targets lose the parent. Time stage fits converge29-34 iterations while Iron hits45; no need to extend a converged negative Time recipe. Remaining frozen additive/rough contrasts were unfinished at inspection. A distinct joint-latent/private-function output covariance is recorded conditionally, not implemented/queued; earlier shared-hyperparameter GP is not this explicit cross-output covariance. No claim of new candidate or physical interaction absence follows from fitted weights.
- REVIEW_14B binds5 more outcomes, seven total inspected in batch14. Centered-RBF dev2 also loses W07(-.360824) and historical uncentered log-RBF(-.138795). All3 interaction models beat their centered additive controls by1.336569-1.471828 points but all lose W07. Rough marginal dev0 improves smooth by+.081851, yet loses W07(-.246183) and widens train-query gap. Other rough outcomes/control were unfinished at this inspection; no seed/iteration sweep of centered RBF. The explicit shared-latent/private-function covariance hypothesis remains conditional until these controls and memory requirements are resolved, not an in-progress model.
- Policy replay now actually selects from three finite prefix-based ordering mutations, using observed suffix positive-gain area within half recorded serial worker cost. Current observed replay selects {policy['selected_policy']} from {len(policy['prefix_job_ids'])} prefix and {len(policy['suffix_job_ids'])} suffix nodes; this is reused-node scheduling evidence, not unseen validation or a full Dream-RSI discovery tree.
- {tests} focused engineering tests passed cumulatively before respective freezes. Latest7 check centered covariance against official sklearn KernelCenterer, brute interaction products and PSD/cross/diag; analytic center and normalization derivatives; rough Matern formula; nominal renaming and query-population isolation; constant fields; previous raw RBF control equivalence; query/selection-label isolation, current-fit reference refit and exact serialized posterior. Prior7 check covariance products/gradients/scalar hyperparameters, clone and log links. Earlier7 check neural tensor factors/anchors/masks/isolation/reload. Earlier9 check fit-only clamped/ranking phases, free control, actual warm hidden formats, frozen provenance, zero-epoch identity and bitwise reload. Earlier11 check sparse routing, partition Attention higher derivatives, joint-PC target movement, energy and prefix causal replay. Earlier10 check two-pass minimax parameter restoration, query isolation, epoch0 warm selection and fit-local evidence. Engineering success is not scientific gain.
- The owned idle controller was reloaded for projected peak-memory admission. No foreign process was signalled, no old directory or Git index/HEAD was modified. Live controller identity is stored in controller.json; do not rely on obsolete PID2840.
- Half-hour supervision: automation `2-22`. At22:00 hand over actual evidence/candidate packages; start no new training after22:00, finish active own tasks, then delete this automation. No competition upload is automatic.
- Official screenshot96.5134 is only archived; its exact artifact association remains unresolved here. It is not a local parent, calibration, training or policy reward input.
- Source and aggregate evidence branch: codex/steel2-until22-20261002. Raw data, row-level labels/predictions and weight packages are excluded.

Records: REVIEW_01/02/03/04/05/06/07/08/09/10/11/12/13A/13B/14A/14B, BATCH_01/02/03/04/05/06/07/08/09/10/11/12/13/14_PROPOSAL, NEXT_PROPOSAL, LOCAL_RESULTS_SUMMARY, INPUT_AUDIT, POLICY_STATE. REVIEW_13A's historical conditional proposal is superseded by tested/frozen BATCH14 without rewriting immutable reviews; REVIEW_14A/B's joint covariance proposal remains conditional. Limited observed-node replay is scheduling evidence, not a full Dream-RSI/RRSI simulator.
''','utf-8')
    print(json.dumps(dict(counts=c,controller_alive=s['controller_alive'],source_only_publication=True)))
if __name__=='__main__':refresh()
