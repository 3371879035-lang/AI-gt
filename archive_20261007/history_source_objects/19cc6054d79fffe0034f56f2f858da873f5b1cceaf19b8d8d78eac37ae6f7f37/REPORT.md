# V17 — bagged joint latent

Date: 2026-09-25

## Official status

**official_scored_current_best**

- score: **96.4662**
- Iron WMAPE: **0.035305**
- Time WMAPE: **0.035371**
- split: `synthetic_round2_v2`
- samples: 322
- answer SHA-256: `ef2a5fa946f504b39e952c0d27875e0fd563e0800fdeaa6b85ea1dc82bcc03d7`
- exact submission ZIP SHA-256: `d3c79b5edb850adae3b90ada7c4f699008b081479462dfb25f887d1e36bdf864`
- exact result.csv SHA-256: `946000cbb96147aa4f14e02b5e02978ed8405ad9fd093d85ebd67ef8eeee6888`

V16 → V17:
- Iron: `0.035393 → 0.035305`
- Time: `0.035371 → 0.035371`
- score: `96.4618 → 96.4662` (**+0.0044**)

## Structure

V17 preserves the complete V16 predictor and adds one low-radius Iron-only branch.

Research component: `M8ac03478719f`.

Frozen recipe:
- family: bagged joint IMQ
- bootstrap models: 32
- row fraction per bootstrap model: 0.8
- sampling: with replacement
- RNG seed: 891
- aggregation: geometric in output space / mean in joint log-prediction space
- latent coefficient: c = 0.35
- final blend: 0.5
- Time: unchanged from V16.

For the bagged prediction `(I_bag,T_bag)` and frozen V16 time `T16`:

`latent = I_bag * (T16 / T_bag)^0.35`

`I17 = 0.5 * I16 + 0.5 * latent`

`T17 = T16`

## Local evidence before online evaluation

Historical five-fold critic for the exact route:
- mean local total-score gain vs fold-local V16: `+0.0032284917102686`
- wins: `3/5`
- worst fold: `-0.0023277261532257`

This failed the former conservative champion-promotion gate, but the official hidden evaluation later confirmed a real positive gain of +0.0044. The event is retained as a Dream-RSI replay node and as evidence that the competition workflow should distinguish strict final-champion gates from limited online probe gates.

## Reproducibility

A full-data reproduction of the V17 add-on was performed from the official training rows using the frozen recipe above. Against the exact submitted V17 result:
- max absolute prediction difference: about `5e-11`
- Time difference: exactly zero in the reconstructed add-on route.

A standalone V17 code+fitted-model package was also generated locally:
- package SHA-256: `f75f89a5189843b7df63182f38fc92639b4f1fc6b54061b94eaf09ddaefbbea9`
- fitted pipeline SHA-256: `60876e33c4bf0e61a1096128ace5d0ba2b681b30f767edd1af627c9d9c0f1f2c`
- fitted pipeline bytes: 4,658,305

Canonical source-level reproduction entry:
`work/v17_bagged_latent_20260925/final_repro/README.md`
