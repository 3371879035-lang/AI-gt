# V16 — pressure-decomposed Time + cross-target propagation

Date: 2026-09-24

## Official status

**official_scored_current_best**

- score: **96.4618**
- Iron WMAPE: **0.035393**
- Time WMAPE: **0.035371**
- split: `synthetic_round2_v2`
- samples: 322
- answer SHA-256: `ef2a5fa946f504b39e952c0d27875e0fd563e0800fdeaa6b85ea1dc82bcc03d7`
- exact submission ZIP SHA-256: `97f28dafef6590a55ba8466ed869187e053c651cc0e63329980ef808466c3219`
- exact result.csv SHA-256: `d58c73ff0979067b80ab97d028776b1860c22d663efd078e6f0f1dfa58005bbd`

V15 → V16:
- Iron: `0.035552 → 0.035393`
- Time: `0.035587 → 0.035371`
- score: `96.4431 → 96.4618` (**+0.0187**)

## Structural discovery

The data satisfy approximately:

`total_press_diff = upper_press_diff + lower_press_diff`

V15/V10 mainly modeled the aggregate pressure-difference signal. Dream-RSI exploration found value in restoring the pressure components and coupling them with `coke_rate`.

Frozen V16 Time structure:
- features: `total_press_diff, upper_press_diff, lower_press_diff, furnace_throat_temp, hot_air_temp, coal_rate, all_quality, air_press_ratio, spout_no, coke_rate`
- P-spline centers = 17
- main roughness alpha = 10
- interaction roughness alpha = 1
- interactions:
  - `coal_rate × all_quality`
  - `lower_press_diff × coke_rate`
  - `upper_press_diff × coke_rate`
- final Time = 65% V15 Time + 35% pressure P-spline Time.

The improved Time estimate is propagated to Iron through the validated cross-target latent mechanism:
- exponent `c = 1.5`
- propagation blend = `0.5`.

## Local evidence before official submission

Across three historical five-fold partitions, the frozen combined candidate beat the fold-local V15-style anchor on **15/15 folds**:

- confirm: mean total-score gain **+0.01858**, worst **+0.01199**
- confirm_additive: mean **+0.01560**, worst **+0.00663**
- screen: mean **+0.01378**, worst **+0.00014**

Additional fresh IID audits were used to attack the Time branch before submission. No hidden test labels were used in model selection.

## Reproducibility resolution

The earlier V15 cold-rebuild discrepancy is resolved. The submitted V15 used IMQ centers over **4%–96% quantiles**; an old note incorrectly said 5%–95%.

With the corrected contract:
- reconstructed V10 max difference vs frozen ≈ `5e-11`
- reconstructed V15 max difference vs exact submission ≈ `5e-11`
- direct-load V16 max difference vs exact submission ≈ `1.1e-10`
- fresh cold-start V16 max difference ≈ `1.0e-10`.

Canonical reproduction code:
`work/v16_pressure_cross_target_20260924/final_repro/`

## RSI interpretation

Dream-RSI redirected budget from saturated ordinary model substitutions toward a new representation: pressure decomposition. RRSI pruned hundreds of locally attractive alternatives and retained a fixed candidate that remained positive across multiple partitions.

This is an engineering adaptation of Dream-RSI/RRSI principles, not a claim that the unreleased complete Dream-RSI codebase was executed.
