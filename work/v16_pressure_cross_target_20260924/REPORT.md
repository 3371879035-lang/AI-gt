# V16 candidate — pressure-decomposed Time + cross-target propagation

Date: 2026-09-24

## Status

- **candidate_unscored**
- Official best remains **V15 = 96.4431**
- V16 does not replace CURRENT_BEST until an official score exceeds V15.

## Structural discovery

The official feature table satisfies approximately:

`total_press_diff = upper_press_diff + lower_press_diff`

The V15/V10 Time lineage primarily modeled the aggregate total pressure difference. Greedy Dream-RSI exploration found that explicitly restoring the two pressure components and coupling them to `coke_rate` is materially more predictive.

Frozen Time model:

- features: `total_press_diff, upper_press_diff, lower_press_diff, furnace_throat_temp, hot_air_temp, coal_rate, all_quality, air_press_ratio, spout_no, coke_rate`
- P-spline centers = 17
- main-effect roughness alpha = 10
- interaction roughness alpha = 1
- interactions:
  - `coal_rate × all_quality`
  - `lower_press_diff × coke_rate`
  - `upper_press_diff × coke_rate`
- final Time = 65% exact V15 Time + 35% new P-spline Time.

The improved Time estimate is then propagated through the already validated cross-target Iron/Time latent structure using fixed parameters:

- latent exponent c = 1.5
- propagation blend = 0.5

## Evidence

Across the three historical five-fold partitions, the fixed combined candidate beats the fold-local V15-style anchor on **15/15 folds**:

- confirm: mean total-score gain **+0.01858**, worst **+0.01199**
- confirm_additive: mean **+0.01560**, worst **+0.00663**
- screen: mean **+0.01378**, worst **+0.00014**

Time-only pressure-decomposition descendants were also attacked with two additional fresh IID five-fold audits. The aggressive 35% Time blend remained positive on most folds, while lower blend weights traded some mean gain for lower tail risk. These fresh folds were not used to infer any hidden test labels.

The search leading here was broad: hundreds of P-spline structures, cross-target stack variants, latent coefficients, residual models, ANOVA kernels, polynomial models, quantile-kernel variants and raw-feature residual pairs were evaluated locally. Most families were pruned.

## Exact frozen artifact

Submission ZIP SHA-256:
`97f28dafef6590a55ba8466ed869187e053c651cc0e63329980ef808466c3219`

result.csv SHA-256:
`d58c73ff0979067b80ab97d028776b1860c22d663efd078e6f0f1dfa58005bbd`

Parent exact V15 ZIP SHA-256:
`26242cc01710d56dcab972ad5371d8cce6a482f4e945220381213d2c036587e8`

Test perturbation versus exact V15:
- mean absolute Iron change ≈ 0.6994 tons
- max absolute Iron change ≈ 3.5146 tons
- mean absolute Time change ≈ 0.4472 min
- max absolute Time change ≈ 2.9232 min

ZIP contract verified:
- 322 rows
- unique sample IDs
- finite positive predictions
- archive contains only `result.csv`
- CRC test passed

## RSI interpretation

Dream-RSI role: history/replay redirected budget away from saturated ordinary model substitutions toward a new structural representation (pressure decomposition).

RRSI role: many locally attractive descendants were pruned; only a fixed candidate that remains positive across multiple partitions is frozen for online evaluation.

This is an engineering adaptation of Dream-RSI/RRSI principles, not a claim that the unreleased full Dream-RSI codebase was executed.
