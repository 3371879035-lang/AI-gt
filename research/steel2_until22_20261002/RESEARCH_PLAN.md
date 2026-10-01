# October 2 structural research, review at 22:00 Beijing

The objective is a meaningful competitive improvement, not a promise of first
place or a requirement that every trial preserve the champion score. Three
submission slots were reported; the user will upload files manually.

The first 30 historical config-by-fold runs completed and none beat their
matched W07 parent. Typed additive dev1 also fits poorly on its own training
rows, so attributing every failure to overfitting would be incorrect. Prior
attention PC has mixed same-origin gains and remains a research opportunity.

The new queue contains six mechanisms/controls on the same three development
folds (18 runs). It changes how information is learned, rather than enlarging
an existing failed Attention recipe:

1. TabM-inspired shared-weight, multi-member supervised ensemble with fit-local
   piecewise numeric features and nominal spout, versus its single-member control.
2. Joint latent/target predictive coding inside that ensemble. Each member is
   supervised; targets actually move during inference, with backbone gradients.
3. ModernNCA-inspired nonlinear neighbor metric with stochastic fit-only
   nonself memory, versus fixed geometry; a separate OOF-parent-residual retrieval
   arm asks whether information not learned by W07 remains in local neighborhoods.

Primary references read by Codex:

- https://github.com/yandex-research/tabm/blob/main/README.md
- https://arxiv.org/abs/2410.24210
- https://arxiv.org/abs/2407.03257
- https://proceedings.iclr.cc/paper_files/paper/2025/file/ecd294194d5155432aab533f7ce0f6fe-Paper-Conference.pdf
- https://github.com/LAMDA-Tabular/TALENT
- https://github.com/yandex-research/tabular-dl-tabr/blob/main/bin/tabr.py

These are local architecture-inspired implementations, not exact official-paper
replications. No outside data, pretrained models or hosted inference are used.
The initial mechanism tests caught and fixed an infinity-mask/temperature NaN
gradient bug before research jobs were frozen. Eight focused tests now pass.
They prove engineering contracts, not competition efficacy or organizer acceptance.

Research provenance: HISTORY_REVIEW.json -> BATCH_01_PROPOSAL.json -> immutable
snapshot hashes -> matched results/curves -> next Codex review and proposal.
The executor only runs these frozen proposals. The language model reads feedback
at half-hour checks and designs the next mechanism. This is not a claim that a
bounded queue fully implements Dream-RSI/RRSI or autonomously writes arbitrary code.

Other AI jobs own their files and processes. This session writes only its own
root, checks process identity, reserves memory/CPU, and never stops another task.
At 21:00 prioritize actual deployment refits; at 22:00 hand over with honest
candidate risks and stop new training starts. Active own tasks may finish after
the checkpoint; no second research night is scheduled.

## Feedback-driven followups actually queued

The first18 runs have now completed; all are negative vs matching W07. The
ensemble improves on its single-member control, but PC improves its same
checkpoint K0 on only1/3 folds. A new local-Taylor/LAD and quadratic readout,
with identical-neighborhood mean control, completed9 more runs. They improve
that control but are still2+ points below W07. Both completed recipe families
are stopped rather than given seed/epoch rotations.

REVIEW_02 binds the next15 frozen runs: FastKAN-inspired compositional edge
functions, additive edge control and true joint PC; ARD Gaussian processes
with fit-only observation noise and either shared or separate target covariance.
Prior work already includes additive splines and kernels. These are explicit
new local recipes and mechanism comparisons, not a claim to have invented
KAN/GP or to be the first to try them in all historical work.

Additional primary sources inspected:

- https://github.com/ZiyaoLi/fast-kan
- https://arxiv.org/abs/2405.06721
- https://scikit-learn.org/stable/modules/gaussian_process.html
- https://proceedings.mlr.press/v162/nader22a.html

The limited exploration replay uses a chronological prefix to derive ordering
statistics and reorders only already observed suffix nodes. Cost is recorded
worker seconds, not a calibrated parallel wall-time simulator. Its protected
new-origin recommendation is attached to the next queue. It is a diagnostic
policy scaffold, not proof of a full Dream-RSI/RRSI system or blind validation.

## Fourth batch: different expert supervision

All42 new runs have completed below matching W07 on the three reused development folds. Both targets separately remain worse on average, so choosing a hidden good target component is not supported. Joint PC improves the composed edge control consistently but does not close its large representation gap. The prior warm pooled objective never allowed its zero-epoch parent checkpoint to win selection. That limits the interpretation of its negative fine-tuning, rather than invalidating all previous results.

REVIEW_03 motivates per-expert physical Time supervision on13 actual fit-local warm bodies, a static bootstrap-members version, and a corrected pooled control. All three include the initial parent as epoch0, and refit uses only selected inner epochs. The two per-member arms freeze coupling but learn expert backbones and median heads. No seed/lr sweep or post-hoc official-score calibration is involved. The hypotheses may still fail; their result is currently unknown.

29 focused engineering tests passed before these frozen jobs were released. The owned idle daemon was reloaded to reserve expected peak RSS before admitting new jobs; no foreign process was stopped or altered.

## Fifth batch: labeled relation Attention

Fourth-batch results are tiny/mixed; corrected pooled control is slightly positive on two folds and epoch0 on the third, not enough to support a breakthrough. REVIEW_04 changes the learned representation to fit-only labeled row context with nonlinear query-to-neighbor value transfer, rather than just geometric label averaging or warm-member fine-tuning. Attention+jointPC and a weighted-mean control receive matched budget. The label context is fit-only OOF residual data; own-row residuals are masked in training. This builds on primary TabR context ideas, but is a new self-written experiment with no external weights or data. No accuracy claim is made before its real outputs.

## Sixth batch: new fit-input learning signal

Codex implemented the proposal after reviewing all60 completed runs. Before fitting OOF residuals, the new encoder learns whole-field masked reconstruction using only its current fit inputs. The12 frozen runs isolate masked representation learning, encoder adaptation and jointPC; a frozen random-encoder control provides the origin comparison. Fixed100-epoch pretraining uses no query features or labels and is repeated on outer refit fit inputs. Separate reconstruction curves and initializer hashes are retained. Six mechanism/scope/reload tests passed; accuracy unknown. This is feedback-driven structural/supervision work, not a claim of a full autonomous paper system.

## Seventh batch: per-relation target supervision

The actual masked12-run batch has no W07 gain. A large input reconstruction improvement does not imply a residual prediction improvement; freezing the encoder helps more consistently than pretraining. This motivates changing supervision and target origin. Each context relation is now supervised individually, while a paired pooled-loss control tests credit assignment. Absolute-target relations and same-origin jointPC provide an origin different from the residual model; a residual-pair arm retains the matched old route. The encoder is frozen, but diagonal metric and temperatures remain trainable. Twelve jobs were frozen after6 engineering contracts passed, with unknown accuracy. No official-score reward or outer-query fitting enters the proposal.

## Eighth batch: distribution and within-row interaction reset

REVIEW_07 records all12 actual pair results. Absolute pair supervision loses to the pooled control on all3 folds and does not fit the training targets well enough; residual pair supervision is mixed. Instead of revisiting neighbor/seed settings, learn a conditional piecewise-uniform histogram using its exactly integrated CRPS, then output its continuous median. Typed numeric groups and the nominal spout token interact within each row through Attention. A same-backbone L1 point head and a same-objective MLP isolate the two changes; direct absolute-target CDF is an independent origin. Each fit rebuilds its own support and prior, query targets never enter refit, and no labeled context or PC is used in this batch. Seven focused contracts passed before freezing; effectiveness is unknown. Architecture-only sources: https://github.com/yandex-research/rtdl-revisiting-models and https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf .

## Ninth batch: noise-sensitive estimation mechanisms

REVIEW_08 records the CDF failure and a fit-only residual diagnostic. Direct field CDF has a large fit/query gap; later residual fitting hurts selection. New field and warm expert routes test a two-pass parameter-neighborhood objective (SAM inspiration), with exact restoration before optimizer updates. Direct field Adam is a new paired control; warm SAM matches historical E217 folds/manifests/seed/max80/lr.0003, and epoch0 remains eligible. A separate empirical-Bayes ARD estimator learns feature relevance and noise scale for explicit global interactions, with additive and legal residual controls. Existing polynomial failures are retained, so only the statistical estimation mechanism is new. All six configurations have frozen budgets; no radius/alpha/seed sweep or official-score feedback. Ten focused contracts passed. Sources: https://research.google/pubs/sharpness-aware-minimization-for-efficiently-improving-generalization/ and https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.ARDRegression.html .

Batch10 changes representational origin to learned oblique oblivious partitions, with learned/fixed routing, Attention and joint-PC controls. NODE architecture inspiration: https://arxiv.org/abs/1909.06312 and https://github.com/Qwicen/node ; original scaled CPU implementation, no weights/data copied. REVIEW_09 binds all18 preceding outcomes and curves. Prefix replay selection now uses actual suffix area and retains protected novel mechanisms; no full-paper autonomous-system claim.

Batch11 follows the observed mismatch between PC energy descent and target error. Explicit correct-vs-permuted fit-pair label-clamped energy phases change supervision, with matched free-consistency controls for field Attention, independent MLP and frozen fit-bound expert hidden representations. No query label is an inference input. This original objective is not a proved likelihood or complete paper reproduction. REVIEW_10 binds actual negative curves/K steps; BATCH_11 binds new source/tests, local W07 and actual prefix-policy replay selection.
