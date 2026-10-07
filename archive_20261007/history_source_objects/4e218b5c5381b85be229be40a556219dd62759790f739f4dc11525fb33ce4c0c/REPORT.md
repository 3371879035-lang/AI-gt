# Greedy parallel RSI continuation — 2026-09-24

Official best is still V7A = 96.3936. No V13/V14/V15 official score exists yet.

## Search policy

Dream-RSI expanded independent model lineages; RRSI kept promotion gates; HGM/Shinka-style archive logic preserved multiple robust lineages instead of collapsing immediately to one local winner.

The broad exact-kernel attempt was too slow, so search switched to finite-basis approximations and paired fold-local comparisons against a reconstructed V10 baseline. Search breadth was increased across kernel families, feature sets, and a small set of pre-registered interactions, while keeping promotion conservative.

## V13 — Matern32 joint basis

- parent structural baseline: V10
- UC 13-feature union
- Matern-3/2 finite basis, gamma=.35, 13 quantile centers, Ridge alpha=.3
- jointly predicts [log(Iron), log(Time)]
- reconstruct latent Iron with V10 Time
- final Iron = 50% V10 + 50% joint-latent; Time = V10
- full local evidence previously frozen:
  - historical critic: 10/10 positive
  - fresh evidence: 10/11 positive
  - fresh mean gain ≈ +0.010917
  - worst fresh split ≈ -0.003372
  - fresh 95% LCB ≈ +0.007328
  - search-exposure-adjusted robust score ≈ +0.000565

## V14 — IMQ joint basis

V14 replaces the Matern32 basis with inverse-multiquadric (IMQ), gamma=.50, 13 centers, Ridge alpha=.3; all other V13/V10 structure is unchanged.

Paired one-seed audit groups, deliberately changing anchor seed:
- anchor seed 42: IMQ 5/5 positive vs V10
- anchor seed 137: IMQ 5/5 positive vs V10
- anchor seed 271: IMQ 5/5 positive vs V10

Across the 15 holdouts:
- wins vs V10: 15/15
- mean score gain ≈ +0.008444
- worst ≈ +0.000809
- 95% LCB ≈ +0.005360
- exposure-adjusted robust score (approx exposure 38) ≈ +0.001696

Direct IMQ-vs-Matern32 pairing:
- IMQ > M32 on 11/15
- mean delta ≈ +0.001584
- worst delta ≈ -0.004011

Therefore V14 is retained as a separate robust lineage, not declared superior to V13.

## Feature-set test

The joint basis was also tested on UC / ALL / IC / TC. On five new paired holdouts:
- UC+IMQ: 5/5 positive, mean ≈ +0.010323
- ALL+IMQ: 4/5, mean ≈ +0.009764
- IC basis variants were negative on average
- TC-only joint basis failed badly

This supports keeping the compact UC representation rather than expanding back to all features.

## Time-basis mirror test

A mirrored Time-only basis lineage was tested with Matern/IMQ/Cauchy/RQ/Laplace/Wendland finite bases. Every tested Time candidate was negative on all five holdouts; the best 25% blend was still about -0.129 total-score points on average. This branch is pruned.

A reverse Time-from-Iron joint-latent reconstruction was also tested (d=.25/.50/.75, weights .15/.25); every variant was negative on all five holdouts. Prune.

## V15 — IMQ + fuel_rate × all_quality interaction

Starting from IMQ+UC, six pre-registered pair choices were screened with one pair block at a time.

fuel_rate × all_quality:
- proposal: 5/5 positive vs V10; mean ≈ +0.016446; worst ≈ +0.011817
- critic: 5/5 positive vs V10; mean ≈ +0.007350; worst ≈ +0.003089
- combined 10/10 positive; mean ≈ +0.011898
- exposure-adjusted LCB remains positive

However, compared directly with the no-pair IMQ branch, the pair wins only 5/10. So V15 is an exploratory sibling, not a replacement for V14.

## Current promotion view

- official best: V7A
- safest unscored high-evidence structural candidate: V13
- broader robust alternative: V14
- higher-complexity exploratory sibling: V15
- V10 remains archived as the parent of this branch
