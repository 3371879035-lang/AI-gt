# E235 strict OOF entry plan

Status: READ-ONLY source audit and execution plan. No training run was started by this note.
Generated: 2026-10-04 (Asia/Shanghai)

## Canonical source

E235 reproduction kit:
D:\AI+钢铁2\research\20261002_until22\user_requested_E235\MODEL_REPRODUCTION

Frozen inference entry:
D:\AI+钢铁2\research\20261002_until22\user_requested_E235\MODEL_REPRODUCTION\run_requested_e235.py

Training mechanism:
D:\AI+钢铁2\research\20261002_until22\user_requested_E235\MODEL_REPRODUCTION\warm_sharpness.py

The E235 deployment model and test package are full-refit artifacts. They must not be reused as an OOF model. The OOF experiment must use fold-scoped warm experts and train only on each fold's train packet.

## Fold manifests

- D:\AI+钢铁2\research\20261002_until22\data\warm_experts\dev0\manifest.json
- D:\AI+钢铁2\research\20261002_until22\data\warm_experts\dev1\manifest.json
- D:\AI+钢铁2\research\20261002_until22\data\warm_experts\dev2\manifest.json

Each manifest has selection and refit stages with 13 expert entries. Before use, verify every entry metadata fit_idx equals the current fold ordered train IDs; verify source/checkpoint/metadata hashes and evaluation_labels_used=false.

## Process boundary

For each fold, run three separate processes:

1. Prep process:
   - reads official train features/labels and fold IDs;
   - writes only train_x, train_y, parent_train, selection_x, selection_y, and held_x/held_parent feature packets;
   - writes held_y to a separate protected evaluation packet;
   - records source/data/fold hashes;
   - train process is never given the held-label path.

2. Train process:
   - opens only the train/selection packets and fold-scoped manifest;
   - calls warm_sharpness.fit_predict with selection_y for internal epoch choice, or with the predeclared fixed E235 settings after selection;
   - uses query_x only as unlabeled held features for inference;
   - serializes model, optimizer/RNG state, curves, source hashes, and train row hash;
   - exits before held labels become readable.

3. Eval/audit process:
   - after train completion and hash sealing, reads held labels once;
   - loads the sealed model and computes held predictions/WMAPE;
   - performs no fitting, no epoch selection, and no source mutation;
   - writes fold result and audit identity.

## Minimal API contract

warm_sharpness.fit_predict(config, x, y, parent, query_x, query_parent, names, seed, selection_y=..., selected_settings=None)

x/y/parent are train-only arrays. query_x/query_parent are held features and frozen parent predictions. selection_y is an inner selection subset taken only from the train packet. Never pass held labels to this call.

## Structural test

Use exact E235 parent predictions and one fixed residual mechanism only:

- Iron output remains byte-identical to parent.
- Time residual is a zero-initialized linear correction over frozen expert Time predictions.
- If an orthogonal basis is used, fit it from train-only rows and project the residual direction against the parent column.
- Keep optimizer, update count, seed, and residual form fixed before blind evaluation.
- Compare against exact E235 parent and a zero-residual control on all three held folds.
- Do not sweep residual width, learning rate, seed, epochs, or projection scale.

Decision: continue only if the residual improves all three held folds or shows a predeclared consistent gain with no Iron regression; otherwise stop this branch and retain the negative result.

This plan is not an official candidate and creates no ZIP.
