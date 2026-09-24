# Post-V15 parallel training — 2026-09-24

Official best: V15 = 96.4431 (Iron 0.035552, Time 0.035587).

## Time block attack

A reduced-cost fold-local Time search rebuilt only the V3 Time ancestry plus the V10 additive Time branch. Two independent 5-fold partitions (10 folds total) evaluated fixed low-capacity residual corrections.

All tested Time refinements failed to beat the V10/V15 Time baseline robustly:
- spline residual: mean score gain -0.000088, 4/10 wins
- depth-1 Cat residual: mean -0.000171, 5/10
- linear Ridge residual: mean -0.000287, 5/10
- HistGradientBoosting residual: mean -0.010324, 4/10
- alternative additive ensemble: mean -0.036489, 0/10

Decision: do not create a Time candidate from this family. Keep Time = V15/V10 0.035587 branch.

## Iron branch search

The online V15 result confirms the fuel_rate × all_quality pair is real but small (+0.0020 total score vs V14).

A new compact IMQ branch comparison was run on two new 5-fold partitions (10 folds) using only the joint finite-basis family. Relative to the fuel_rate × all_quality branch:
- total_press_diff × all_quality branch: 10/10 wins, mean proxy score gain +0.034306
- 50/50 log-space fq/tq ensemble: 10/10 wins, mean +0.025358
- 25% step from fq toward tq: 10/10 wins, mean +0.015136, worst +0.004649
- 50% step: 10/10 wins, mean +0.025358, worst +0.002420
- 75%/100% steps had one negative fold each.

Important limitation: this is a branch-level proxy screen, not a full fold-local reconstruction of the complete V15 ancestry. Therefore V16 candidates are exploratory siblings, not promoted over V15.

## V16 exploratory candidates

Both candidates keep official V15 Time unchanged.

V16-safe:
`Iron = V15_Iron + 0.25 * (raw_tq - raw_fq)`

V16-balanced:
`Iron = V15_Iron + 0.50 * (raw_tq - raw_fq)`

Here raw_fq/raw_tq are full-data IMQ joint-basis latent reconstructions using respectively fuel_rate×all_quality and total_press_diff×all_quality interaction blocks.

V16-safe changes Iron by mean 0.269 tons / max 2.079 tons vs V15.
V16-balanced changes Iron by mean 0.537 tons / max 4.158 tons vs V15.

These are NOT official scores and are not marked preferred until a stronger full-lineage audit is completed.
