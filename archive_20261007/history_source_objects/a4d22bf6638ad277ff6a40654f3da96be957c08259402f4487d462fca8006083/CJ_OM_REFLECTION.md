# CJ-OM K=4 reflection

Status: completed 195/195 strict row-excluding jobs; no submission ZIP.

## What was tested

Each outer fold used four deterministic hash blocks. For each of 13 fixed E235 recipes, every held block was predicted by a fresh model trained on the other three blocks. That produced exact-once row-excluding OOF member matrices. A fixed nonnegative leave-one-member-out simplex ridge (`lambda=0.01`) and a fixed residual orthogonalized against intercept, parent Time, and CJ mixture were then fit on those OOF rows. Outer-valid labels were read only after all frozen predictions were assembled, for metric-only evaluation.

Source SHA: `24742f66dd3e40fe85d28218e8062f55a86b74c9501bc0602247bec6cdbf6f49`.
Dataset SHA: `bb67ba7d846f9f0cd8fb3930b02cdab968a2c7f022ff322d5d8fb2a1d9d28841`.
Protocol SHA: `f95e0375746ebe7ab5c9f0f6e8837eafcadb4bad50f272b4ee31bba1a7227abd`.
Freeze SHA: `69b05bedbfdd083a51b1c7a286663519a60b03288d063520f221a3b56a5ca0a1`.

## Result

- dev0: parent `0.037413272`, CJ-OM `0.037998184`, delta `-0.000584913`.
- dev1: parent `0.035544453`, CJ-OM `0.036006687`, delta `-0.000462235`.
- dev2: parent `0.036682431`, CJ-OM `0.036636786`, delta `+0.000045645`.

Only one of three folds improved, and mean delta is negative. The required deployment threshold was positive on at least two folds and mean Time WMAPE gain above `0.000128`; it was not met. No ZIP is authorized.

## Decision

Stop this combination line. The negative result is valid evidence against this fixed CJ-OM equation, not against all possible new structures. It shows that row-excluding expert disagreement has little stable complementary signal here; a signed residual can amplify fold-specific noise even after cross-fitting. More members, wider gates, epoch sweeps, or lambda sweeps are not justified by this evidence.
