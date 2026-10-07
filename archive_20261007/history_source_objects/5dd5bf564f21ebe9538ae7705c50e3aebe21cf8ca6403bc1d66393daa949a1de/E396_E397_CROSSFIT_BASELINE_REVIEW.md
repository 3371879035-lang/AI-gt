# E396/E397 crossfit baseline review

Read-only review of archived `D:\AI+钢铁2\research\20261002_until22` artifacts. No training, no official score, and no submission package.

## Evidence

- E396 source: `crossfit_disagreement_routing.py`, source SHA recorded in result JSON as `6d788524321e4fc0aa652c3e9fa3fbab1b2e6ec500ea291babbdd39a558a76b4`.
- It rebuilds 13 members on three folds and records `routing_fit_member_values_are_crossfit=true`, `heldout_teacher_labels_excluded_from_training_and_stop=true`, and exact-once OOF coverage.
- E396 dev0 local outer score: `96.24433090416676`; same local parent score identical, delta `0.0`.
- E396 dev1 local outer score: `96.35150983529529`; same local parent score identical, delta `0.0`.
- E397 aligned committee also has identical parent score on both archived folds.

## Interpretation

Cross-fitting removes the earlier in-sample feature leakage, but the learned conditional disagreement route stayed at epoch 0 or had no outer benefit. Therefore “OOF expert disagreement” is necessary for an honest residual learner but is not sufficient for a deployment gain. A new line must change the supervised equation or the expert-combination constraint; repeating the same gate/epoch/seed is rejected.

This review reuses the historical development partition and is local-only. It cannot be treated as an official score or as a fresh untouched-world confirmation.
