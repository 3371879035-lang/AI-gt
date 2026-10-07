# Dream-RSI x RRSI greedy audit — 2026-09-24

## Decision

No new numbered version and no new competition submission are released. Official best remains V15: score 96.4431, Iron WMAPE 0.035552, Time WMAPE 0.035587. CURRENT_BEST.json is not modified.

## Executed work

Four local worker processes, one numerical/model thread each.

- 574 distinct candidate configurations actually trained across three research rounds.
- 1,148 candidate-fold fits in two-fold proposal screens.
- 140 candidate-fold fits for 28 frozen candidates on five confirmation folds.
- 150 candidate-fold fits for 15 final Time candidates across two five-fold partitions.
- Total: 1,438 candidate-fold fitting tasks and 3,734 candidate/weight/fold score rows.
- Counts exclude ancestor rebuilds, artifact-recovery fits, replay simulations, pure mixture rescoring, and the retained full-data research component.

The third-round pool contained 164 configurations; only 140 were actually run. The other 24 are not counted as completed.

## Dream-RSI and RRSI adaptation

Nine replay scheduling policies were tested on already observed first-round outcomes, with ten random orderings per policy. No unobserved model performance was simulated. To preserve broad exploration, the best replay policy among epsilon >= 0.3 policies was deployed: ucb_1.0_eps_0.3. It allocated a 140-configuration third round using only completed candidate feedback. Launch/completion events and observations available at each launch are retained.

Candidates covered finite bases, joint interactions, feature/target representations, robust losses, exact additive kernels, penalized splines, feature-specific roughness, power targets, and projection functions. These are this project's engineering adaptations of Dream-RSI and RRSI, not a claim of executing their complete original agent frameworks.

RRSI-style final gates were frozen before the final audit: both phases require mean score gain >= 0.01, at least 80% positive folds, worst fold >= -0.01, plus conservative resampling/search-exposure diagnostics. The latter are heuristic diagnostics, not calibrated post-selection guarantees. All finalists fail the practical mean-gain floor even without the additional exposure penalty.

## Final Time-only results

Each weight below was frozen before final evaluation. Gains are LOCAL mean total-score differences with Iron held identical, not predicted official scores.

| Candidate | Weight | Cached confirmation | New partition | Positive folds |
|---|---:|---:|---:|---|
| P0217 penalized Time spline | 0.25 | +0.007920 | +0.005477 | 5/5, 4/5 |
| T0013 roughness variant | 0.25 | +0.008164 | +0.005477 | 5/5, 4/5 |
| T0014 stronger feature roughness | 0.25 | +0.006484 | +0.003682 | 4/5, 3/5 |
| T0085 power target | 0.25 | +0.001721 | +0.000979 | 3/5, 3/5 |

New partition seed: 2026092447. Time ancestors were rebuilt within each fold with model seeds 42/137/271. This is still the same historical 2754-row training set, not new independent data. No finalist was promoted.

## Reproducibility findings

The original V15 prediction CSV was recovered by reversing the documented V16A model delta. Its SHA-256 exactly matches the originally recorded V15 CSV:

`2aebac6929e2673b91dc77b1dcf4aded08b87bdc0b93dddd3bd80d9f4947bb98`

This restores our own predictions, not hidden labels. The V10 pipeline was cold-start retrained from official data; max prediction difference from its frozen CSV was about 4.997e-11 and saved-model reload difference was zero. The independently rebuilt V15/V10 Time baseline matched V15 Time within 4.994e-11.

Important remaining gap: the documented V15 Iron recipe does not exactly reconstruct the submitted Iron predictions (mean absolute difference about 0.222 tons, maximum about 1.618 tons). All `v15_documented` Iron results are only research-proxy comparisons and are not promotion evidence. Final Time-only comparisons remain valid because the common Iron term cancels exactly from the score difference.

A verified computation simplification was also retained: the identical-kernel c=0.35/c=0.50 KRR latent models geometrically average to c=0.425 by linearity in targets. This saves duplicate kernel solves; it is not an accuracy gain and does not apply to nonlinear CatBoost target models.

Thirteen tests passed. Final fold scores were independently recomputed from saved predictions. ZIP CRC and per-file manifest verification passed. No official leaderboard submission was made.

## Full evidence artifact

Complete source, configurations, fold indices/predictions, scheduler traces, data hashes, recovered references, tests and research components are in the conversation attachment:

- File: `DreamRSI_RRSI_greedy_research_20260924.zip`
- Bytes: 19415416
- Members: 2039
- SHA-256: `80e027c2198234ed3342399fbbd28442df9e313798b86537b4c8ff92b708d2a1`

This repository entry stores the report and artifact fingerprint, not the entire binary evidence package. The attachment is a research archive, NOT a competition submission ZIP.

## Primary references

- Dream-RSI project: https://www.dream-rsi.com/
- RRSI official implementation: https://github.com/google-research/rrsi
- Cawley and Talbot (2010), model-selection overfitting: https://www.jmlr.org/beta/papers/v11/cawley10a.html
