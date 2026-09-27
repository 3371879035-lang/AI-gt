# R05 completed mechanism review

Scope: dev0/dev1/dev2 only, two matched expert seeds, fixed half-MDV2 Time deployment, 2065 rows. This review did not access confirmation predictions or competition test files. Official best stays 96.5067; no local score below is an official forecast.

## Matched results

| Recipe | Pooled development score | Delta versus its matched control | Delta versus current ProductAugmented reference |
|---|---:|---:|---:|
| R04 augmented joint / all three R05 controls | 96.290225 | 0 | -0.001808 |
| Explicit product tokens in Attention | 96.285959 | -0.004266 | -0.006073 |
| Carry main optimizer moments | 96.290676 | +0.000451 | -0.001357 |
| Carry moments + slow main updates | 96.287269 | -0.003408 versus normal-speed carry | -0.004764 |
| Median stopping over three partitions | 96.289984 | -0.000241 | -0.002048 |

All 18 control outputs (3 branch controls x 3 folds x 2 seeds) exactly reproduce the corresponding R04 augmented-joint prediction arrays AND fitted-training predictions. `R05_CONTROL_RECEIPT.json` records that independent check. Thus the comparison is not confounded by accidentally different reference pipelines.

The batch has 60 job executions, including 18 repeated reference jobs and 42 candidate/control jobs. These are not 60 new architectures: three controls intentionally repeat one baseline to isolate each mechanism.

## Optimizer continuation: a tiny measured gain, not a resolved bottleneck

All six fold/seed warmup-main predictions are identical across reset, carry, and slow-carry recipes. For both carry modes, recorded main Adam moment hashes at transition exactly equal their warmup hashes. The change is implemented as declared.

Two-seed pooled continuation gains only +0.000451 over reset and remains -0.001357 below current ProductAugmented. Individual-seed comparisons are not uniformly positive: seed260927 improves +0.002159 over its reset control, while seed260928 loses -0.002925. The small two-seed ensemble gain therefore is not broad evidence that resetting was the central problem. The score of an averaged prediction need not equal the mean of the two scores.

Prediction-component decomposition, using the same fixed half-MDV2 deployment:

| Recipe | Warmup main → final main | Final main → full model with Attention | Total post-warmup change |
|---|---:|---:|---:|
| Reset joint | -0.002501 | +0.001647 | -0.000854 |
| Carry joint | -0.002344 | +0.001940 | -0.000404 |
| Carry + slow main | -0.000328 | -0.003483 | -0.003811 |

The components telescope exactly and are reconstructed from saved per-row outputs in `OBJECTIVE_COMPONENTS.json`. They are sequential prediction decompositions, not independent causal ablations: main and Attention were jointly trained.

Slow updates reduce average deployed main movement from 0.2664 to 0.0824 minutes, but the Attention contribution becomes negative. Merely preventing main drift does not make the residual model learn a better correction. Conversely, normal-speed carry increases mean main movement to 0.3396 minutes and Attention movement to 0.3641 minutes without a meaningful pooled breakthrough.

A concrete overfit warning survives carry: dev2/seed260928 selects 94 post-warmup epochs instead of 35. Training Time WMAPE improves 0.035191 → 0.033691, but outer Time WMAPE worsens 0.037588 → 0.038240. Its inner stopping score looked substantially better, illustrating why inner improvement cannot replace outer matched evidence.

## Three-partition stopping: honest implementation, negligible benefit here

The old two-seed variance changed both initialization and split, so it could not originally be attributed solely to split instability. The new experiment isolates the split mechanism by holding each expert's model RNG constant.

| Fold / seed | Three selected epoch counts | Median used for final refit | Original single-split epoch |
|---|---|---:|---:|
| dev0 / 260927 | 32, 50, 57 | 50 | 32 |
| dev0 / 260928 | 21, 9, 23 | 21 | 21 |
| dev1 / 260927 | 33, 45, 58 | 45 | 33 |
| dev1 / 260928 | 54, 28, 64 | 54 | 54 |
| dev2 / 260927 | 61, 14, 28 | 28 | 61 |
| dev2 / 260928 | 35, 23, 58 | 35 | 35 |

All six medians equal the actual final post-warmup refit epochs. Seed260928 final predictions are exactly unchanged in all three folds, as expected because its median equals the original epoch. The mechanism changes seed260927 only, with pooled deployment delta -0.000241. Across-fold changes versus the matched two-seed control are +0.001507, -0.001120, -0.001137. This does not support further stopping-partition sweeps as today's main research direction.

The main audit now preserves all three curves and epoch/partition metadata, and draws the median epoch explicitly. The implementation review's initial curve-presentation concern has been addressed.

## Structural conclusion for the next branch

R05 isolates three plausible weaknesses but none provides a reliable advantage over the current ProductAugmented reference. More product tokens worsen the middle fold, carrying optimizer history helps only marginally, and suppressing main drift or averaging stopping decisions does not fix the residual problem.

The next planned line is materially different: initialize from the exact current ProductAugmented backbone and freeze it while learning a new residual representation, rather than assuming the R04 warmup approximates the current backbone. This directly separates a genuinely useful residual from drift in an already effective predictor. It is a hypothesis currently under implementation, not a completed or validated improvement. No additional R05 tuning is recommended from this evidence.

Reproduce the objective decomposition with `D:\python\python.exe work/structural_dream_20260927_r05_diagnostics/objective_components.py`.
