# Anti-overfit search round — 2026-09-23

Official best remains V7A = 96.3936. Preferred unscored candidate remains V10.

This round deliberately reduced search freedom. New hypotheses were pre-registered and evaluated against two frozen OOF partitions (proposal and critic) before any promotion. No new candidate passed.

## Guardrail

A family is promotable only if:
- proposal and critic win rate >= 80%;
- worst fold gain >= -0.005;
- mean gain in both stages >= +0.002 score;
- search-exposure-adjusted conservative LCB > 0.

Robust score:
`min(LCB95_proposal, LCB95_critic) - 0.001 * log(1 + exposure)`.

This is intentionally conservative. It is a local screening rule, not a claim that CV equals hidden-test performance.

## Rejected target-representation hypotheses

All values below are total-score gain relative to the locally reconstructed V9 baseline.

| Candidate | Proposal wins | Proposal mean | Critic wins | Critic mean | Decision |
|---|---:|---:|---:|---:|---|
| adaptive c latent | 0/5 | -0.032536 | 0/5 | -0.030636 | reject |
| quadratic g(log Time) + Cat residual | 0/5 | -0.033766 | 0/5 | -0.032860 | reject |
| spline g(log Time) + Cat residual | 0/5 | -0.043774 | 0/5 | -0.047977 | reject |
| PLS shared latent, 15% diversity | 0/5 | -0.169678 | 0/5 | -0.170086 | reject |

## Low-capacity blend checks

- Geometric vs arithmetic final Iron blend: about +0.000011 proposal / +0.000039 critic. This is far below a credible effect size; no candidate created.
- Geometric Time blend was slightly negative; reject.
- Historical V12-style Iron weight increase (0.50 -> 0.65 on the V9 single-c branch):
  - proposal 4/5, mean +0.001947, LCB95 -0.000532
  - critic 3/5, mean +0.002384, LCB95 -0.000196
  - exposure=30 -> robust score -0.003966
  - reject.
- Time additive weight increase 0.75 -> 1.00:
  - proposal 2/5, mean -0.002328
  - critic 1/5, mean -0.004809
  - reject.

## Expensive fresh audit

A fully fresh 10-fold run that rebuilt the complete V7A ancestry plus multiple O(n^2) additive-kernel candidates was attempted first. The 4-worker job exceeded the execution window before producing any complete fold metrics. No score was inferred from an incomplete run and no candidate was created from it.

## Decision

Do not create V13 from this round.
V10 remains the preferred unscored candidate.
Rejected hypotheses are preserved so future RSI agents do not repeatedly rediscover them.
