# Post-CJ-OM actor decision

## Decision

Stop new scientific admission before the 10:00 BJT cutoff. CJ-OM does not meet its predeclared candidate gate, and a fresh structure cannot be honestly frozen, trained, audited, and evaluated blind before the deadline. No ZIP is produced.

## Evidence

The saved K4 result reports Time-WMAPE deltas versus the frozen parent (positive means improvement):

| arm | dev0 | dev1 | dev2 | mean |
|---|---:|---:|---:|---:|
| equal | -0.000369268 | +0.000037050 | -0.000058058 | -0.000130092 |
| CJ | -0.000372209 | +0.000023807 | -0.000038752 | -0.000129051 |
| CJ-OM | -0.000584913 | -0.000462235 | +0.000045645 | -0.000333834 |

The declared candidate gate required all three folds to be nonnegative and mean gain above 0.000128. It failed. The 276-row selection query was excluded from the selection fits but is not a pristine holdout; therefore this result stops the recipe but does not prove that no complementary expert signal exists.

## What would be a real next mechanism

The only source-backed next mechanism found in the bounded history is a staged GAMI-style estimator: learn a shared target-specific one-dimensional main function, freeze it, then learn four fixed two-dimensional pair residuals with a marginal-clarity penalty. The matched controls are unpenalized pair training and clarity-penalized pair training from identical state and batches, alongside the frozen E235 parent. This changes the supervision equation and the function decomposition; it is not another blend, seed, epoch, width, or lambda sweep.

The proposal is not admitted in this deadline window. It still requires a new immutable freeze, source/data/state hashes, fresh-process save/restore, and a blind outer gate before any deployment package. The proposal source remains at `D:\AI+钢铁\research\cross_project_diagnosis_20261004\new_method_v1\actor\SOURCE_BACKED_PROPOSAL.json`.

## Integrity

No training started from this actor, no frozen source was modified, no official score was used as reward, and no candidate ZIP was emitted.
