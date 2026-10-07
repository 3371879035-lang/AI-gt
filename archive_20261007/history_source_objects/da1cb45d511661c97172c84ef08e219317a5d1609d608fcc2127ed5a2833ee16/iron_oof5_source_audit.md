# iron_oof5 source audit (read-only older project)

Generated UTC: 2026-10-04T09:23:30.211007+00:00

## Source and provenance

- Older source root (read only): D:\AI+钢铁1\repro_repo\_stage\structural_dream_20260927_r20_mechanisms
- Candidate implementation: oof5.py SHA256 d615ebd9a3ea690114d82aa59158f3895c08cb110d9f833f16f7bbabe63508b7
- Dispatch wrapper: neural.py SHA256 293923cfe87ed424c99c288ccd411fc8a19624ca5c020d274e4fe646eaf99077
- Parent implementation (3-fold): D:\AI+钢铁1\repro_repo\_stage\structural_dream_20260927_r19b_oof_mix\neural.py SHA256 938a42fd72bb910c38a164070ae411424b8760a563cfe25d95c9f5568e5cba5f
- Candidate result artifacts are historical development-fold records only; no official test or confirmation labels were used.
- No old prediction cache is copied or treated as a new result.

## Actual mechanism

oof5_iron calls legacy V20Y as baseline and the r17 soft_tree branch (shared=False, two seeds). In five-fold training OOF it estimates one convex coefficient from tap_iron only, using a weighted median of pointwise interpolation knots. It then refits both models on all training rows and deploys:

- iron = (1-alpha)*V20Y_iron + alpha*soft_tree_iron
- time = V20Y_time exactly

This is an iron-only complement/calibration mechanism. It does not train or optimize a dual-target correction and cannot by construction synchronously improve time.

## Historical evidence

|fold|job|raw iron WMAPE|raw time WMAPE|OOF alpha|
|---|---|---:|---:|---:|
|dev0|iron_oof5|0.037670171988|0.037185662200|0.02814798909657477|
|dev0|iron_oof_mix|0.037684783473|0.037185662200|0.012491193384574939|
|dev0|fresh_iron_control|0.037700110181|0.037185662200|0.0|
|dev1|iron_oof5|0.037317160002|0.035907180778|0.06371140934613824|
|dev1|iron_oof_mix|0.037312222480|0.035907180778|0.07466227673883646|
|dev1|fresh_iron_control|0.037425350761|0.035907180778|0.0|

For r20 iron_oof5, dev0 raw metrics are iron 0.037670171988, time 0.037185662200; dev1 are iron 0.037317160002, time 0.035907180778. There is no dev2 result in this historical batch. The surrounding r20 deployment feedback used a single development fold and is screening evidence only.

## Reusable minimal design (if reimplemented)

1. Copy/adapt only the source-backed model calls into a new output directory under D:\AI+钢铁3; do not import old result arrays as training data.
2. Rebuild canonical three folds from the current official training files and verify row hashes.
3. Fit V20Y and the soft-tree branch on each fold training set; learn coefficients only from nested training OOF rows.
4. For the current requirement, fit a two-output coefficient or gated residual with a hard per-fold and mean gate requiring both iron and time WMAPE to improve versus frozen W07. Reject the iron-only recipe.
5. Save source/config/seed/optimizer state and fresh predictions; compare row-excluded valid metrics. Do not make an official submission unless all required gates pass and deployment is separately audited.

## Limitations

- Historical r20 has only dev0/dev1 and a single candidate seed; it is not evidence of an all-fold improvement or official gain.
- Its small iron gains are not evidence that five-fold OOF is causal; r20 also changes source revision and surrounding deployment context.
- Because time is copied from baseline, any apparent joint score movement is not a learned time gain.
