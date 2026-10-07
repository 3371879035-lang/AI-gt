# V18D — CatBoost latent + q06 bag combination

## Official result
- status: **official_scored_current_best**
- score: **96.4723**
- Iron WMAPE: `0.035183`
- Time WMAPE: `0.035371`
- split: `synthetic_round2_v2`
- samples: 322
- answer SHA-256: `ef2a5fa946f504b39e952c0d27875e0fd563e0800fdeaa6b85ea1dc82bcc03d7`
- exact submission ZIP SHA-256: `0b334d8f26c43c3ed8f510c201cf62054a0c9c806994bea9e031e00e43f5e425`
- exact result CSV SHA-256: `bb2568caf1a960b38cb90aa82d39d5ed4118833d3a5b27918cdc65e04d926448`

V17 → V18D:
- Iron: `0.035305 → 0.035183`
- Time: unchanged `0.035371`
- score: `96.4662 → 96.4723` (**+0.0061**)

## Frozen construction
V18D combines two distinct weak descendants of V17.

### q06 bag branch
Rebuild the 32-bootstrap joint IMQ family using:
- 80% row bootstrap with replacement;
- seed 891;
- 13 centers, gamma 0.5, Ridge alpha 0.3;
- quantile centers 0.06–0.94 instead of V17's 0.04–0.96;
- c=0.35 latent reconstruction using V17 Time.

Let `L_old` be V17's original bag latent and `L_q06` the new latent:
`I_bag = I17 + 0.5*(L_q06-L_old)`.

### orthogonal CatBoost latent branch
Train CatBoost on
`z = log(Iron) - 0.35*log(Time)`
using engineered pressure/fuel/thermal coordinates.

Frozen parameters:
- iterations 350
- depth 4
- learning rate 0.035
- L2 leaf reg 10
- loss MAE
- random seed 42

Reconstruct:
`I_cat = exp(z_hat + 0.35*log(T17))`.

Final:
`I18D = I_bag + 0.10*(I_cat-I17)`
`T18D = T17`.

## Reproduction
A clean local cold-start from the official 2754-row training data reproduced the exact submitted V18D CSV **byte-for-byte**:
- max absolute difference: 0.0
- generated CSV SHA-256: `bb2568caf1a960b38cb90aa82d39d5ed4118833d3a5b27918cdc65e04d926448`
- fitted pipeline SHA-256: `b2f999a734789765983666acbff4238012a3c11f3204936984b031f31e4d56c9`
- fitted pipeline bytes: 4,944,471

Canonical reproduction entry:
`work/v18d_cat_bag_combo_20260925/final_repro/README.md`

## Dream-RSI lesson
V18D is a successful cross-lineage composition node. The online result supports continuing to search compositions of structurally different weak descendants rather than requiring each child to prove itself online first.
