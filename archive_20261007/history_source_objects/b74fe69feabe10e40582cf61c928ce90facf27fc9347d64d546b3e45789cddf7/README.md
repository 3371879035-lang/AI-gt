# Dream-RSI × RRSI-v2 Round2 V5 — candidate

This folder freezes the V5 candidate built after official V3 score **96.3723** and the rejected V4 branch.

## Frozen design

- **Iron is inherited exactly from official V3**.
- Time keeps the V3 seven-feature structure and the same `coal_rate × all_quality` 6-knot tensor-spline surface.
- The only V5 edit is **2% train-quantile clipping on the spline/tensor-spline main-function inputs**.
- Residual CatBoost still sees raw features and remains depth 2 / 1800 / lr .025 / L2 20.
- Direct log-target CatBoost still sees raw features and remains depth 4 / 1100 / lr .035 / L2 6.
- Final Time remains `0.70 * residual-family + 0.30 * direct CatBoost`.
- Seeds remain `42, 137, 271`.

## Why this differs from V4

V4 overfit the validation procedure: many random row splits agreed, but the online result worsened. V5 therefore uses a stricter RRSI-v2 hierarchy:

1. proposal regions,
2. unseen critic regions,
3. a one-time feature-region vault.

The 2% clipping level was frozen **before** the vault was opened.

## Retired vault evidence

- Vault cluster 7: Time WMAPE `0.0358861155 -> 0.0353472907` (gain `0.0005388248`)
- Vault cluster 9: Time WMAPE `0.0441987188 -> 0.0364185497` (gain `0.0077801691`)

These vault regions are now retired and must not be reused to tune V5.

## Frozen artifacts

- submission ZIP SHA-256: `001cb6f544f4e601de8f21d1a954371cf62e94791980f44fa216ae64412b6ef1`
- result CSV SHA-256: `07c48589704e840540758eb5db1730882ec81da45dcf8ff21b70ca4f4e730dbb`

Status at freeze time: **candidate / not yet scored by the platform**.

Do not overwrite this folder. If V5 is scored, update only score/status metadata while preserving the exact submission bytes and recipe.
