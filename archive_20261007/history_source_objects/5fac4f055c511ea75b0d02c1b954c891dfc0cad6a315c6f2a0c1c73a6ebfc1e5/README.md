# Dream-RSI × RRSI-lite Round2 V4 — candidate

This folder freezes the V4 candidate built after official V3 score **96.3723**.

## Frozen design

- **Time is inherited exactly from official V3**. No V4 time edit survived RRSI audit.
- Iron keeps the same 12-feature low-dimensional subset as V2/V3.
- Iron main adds an explicit nonlinear 2D tensor-spline surface for `all_quality × coal_rate`.
- Interaction surface: 4 quantile knots, cubic degree, Ridge alpha 30.
- The stronger explicit main function allows the Iron residual CatBoost to be pruned to depth 1.
- Iron residual: depth 1, 2400 iterations, learning rate 0.02, L2 30, RMSE on log residual.
- Iron direct CatBoost: depth 4, 1100 iterations, learning rate 0.035, L2 6.
- Seeds: `42`, `137`, `271`.
- Final Iron: `0.70 * (0.70 pair-surface residual + 0.30 direct CatBoost) + 0.30 frozen V1 all-feature Iron`.

## RRSI evidence

The retained Iron branch survived proposal, full-family critic, final worlds, and a 3-seed audit.

Full-family critic score contributions:
- `+0.021571`
- `+0.023662`
- `+0.026895`

Final-world score contributions:
- `+0.021967`
- `+0.025672`
- `+0.013932`

Independent 3-seed audit:
- V3-style Iron WMAPE: `0.0374773408`
- V4 Iron WMAPE: `0.0370224267`
- score contribution: `+0.0227457`

Branches pruned by RRSI include:
- Time second interactions after the full residual family was reattached
- Time depth-1 residual after audit
- Iron second interaction
- RBF-SVR
- raw residual learning
- log-MAE residual after audit
- global scale/shift calibration

## Frozen artifacts

- submission ZIP SHA-256: `790e885862416d6d3d6198b00344111c49277ff365c5458ae0d747abf3f5fb09`
- result CSV SHA-256: `3b4971af5bdd26130dfadbca928d35722824b50c0cc47997daedf474e2bb16f7`

`submission.zip.b64` preserves the exact candidate submission bytes.

Status at freeze time: **candidate / not yet scored by the platform**.

Do not overwrite this folder. If V4 is scored, update only status/score metadata while preserving the frozen model recipe and submission bytes.
