# V16A air_speed delta candidate — 2026-09-24

Official best remains **V15 = 96.4431**.

V16A was proposed by strict OOF residual archaeology on the V15-like Iron branch. Among omitted features screened, `air_speed` was the only feature that consistently improved the compact UC joint basis.

## Evidence

Initial two 5-fold screens (anchor seed 42):
- air_speed joint basis beat the UC basis on 7/10 direct pairings.
- combined mean extra score vs UC ≈ +0.001935.

Fresh paired audits with different anchor seeds:
- audit 1 (anchor seeds 137/271): 8/10 direct wins; mean +0.001699; worst -0.000627.
- audit 2 (new holdouts, anchor seeds 137/271): 9/10 direct wins; mean +0.001854; worst -0.000111.

Across all 30 direct air_speed-vs-UC comparisons:
- 24/30 positive
- mean ≈ +0.001829
- worst ≈ -0.001411
- 95% lower confidence bound ≈ +0.001176.

## Frozen construction

To minimize online perturbation radius, V16A preserves the **exact V15 submission** and applies only the model-based feature-set delta:

```
delta = 0.5 * (raw_IMQ_UC_plus_air_speed - raw_IMQ_UC)
Iron_V16A = Iron_V15_exact + delta
Time_V16A = Time_V15_exact
```

Both delta models use:
- IMQ finite basis
- gamma = 0.5
- 13 quantile centers
- Ridge alpha = 0.3
- existing fuel_rate × all_quality interaction
- V10 Time for latent reconstruction.

Test-set perturbation vs V15:
- mean absolute Iron change ≈ 0.524 tons
- max absolute Iron change ≈ 2.700 tons
- Time change = 0.

## Pruned V17 interaction attempts

Starting from UC+air_speed, three pre-registered extra interactions were tested:
- air_speed × consumption
- air_speed × fuel_rate
- air_speed × all_quality

Across two later five-fold partitions, each extra interaction was worse than the air_speed-only basis on average. No V17 candidate is promoted.

## Reproducibility caveat

V16A is intentionally an experimental delta candidate that depends on exact frozen V15/V10 parent outputs. If it wins official evaluation and becomes the intended final submission, an end-to-end standalone reconstruction must be built and cold-start audited before the organizer code deadline.
