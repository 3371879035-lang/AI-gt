# Dream-RSI round-2 freeze index

| Version | Status | Score | Frozen location |
|---|---|---:|---|
| Historical pre-Dream-RSI V2 | official | 96.2534 | `work/round2_v2_20260922_96.2534/` |
| Dream-RSI-lite V2 | official | 96.3589 | `work/dreamrsi_round2_v2_20260922_96.3589/` |
| Dream-RSI-lite V3 time-surface | official | 96.3723 | `work/dreamrsi_round2_v3_20260923_candidate/` |
| Dream-RSI × RRSI-lite V4 | official / rejected | 96.3619 | `work/dreamrsi_rrsi_round2_v4_20260923_candidate/` |
| Dream-RSI × RRSI-v2 V5 clipping | official / rejected | 96.3690 | `work/dreamrsi_rrsi_v5_20260923_candidate/` |
| Dream-RSI × RRSI-v2 V6 latent-joint | official | 96.3848 | `work/dreamrsi_rrsi_v6_20260923_candidate/` |
| Dream-RSI × RRSI-v2 V7A SBCO | official | 96.3936 | `work/rsi_tournament_20260923/V7A/` |
| V13 Matern32 joint | official | 96.4345 | `work/greedy_parallel_v13_v15_20260924/` |
| V14 IMQ joint | official | 96.4411 | `work/greedy_parallel_v13_v15_20260924/` |
| V15 IMQ + fuel_rate×all_quality | official | 96.4431 | `work/greedy_parallel_v13_v15_20260924/` |
| V16 pressure decomposition + cross-target | official | 96.4618 | `work/v16_pressure_cross_target_20260924/` |
| **V17 32-bootstrap joint latent** | **official / current best** | **96.4662** | `work/v17_bagged_latent_20260925/` |

## Current best

V17 is the current-best pointer.

- Iron WMAPE: `0.035305`
- Time WMAPE: `0.035371`
- Score: **96.4662**
- exact ZIP SHA-256: `d3c79b5edb850adae3b90ada7c4f699008b081479462dfb25f887d1e36bdf864`
- exact CSV SHA-256: `946000cbb96147aa4f14e02b5e02978ed8405ad9fd093d85ebd67ef8eeee6888`

Reproduction entry:

`work/v17_bagged_latent_20260925/final_repro/README.md`

## V17 replay lesson

The exact V17 route had only modest historical five-fold evidence:
- mean gain `+0.003228`
- 3/5 wins
- worst `-0.002328`

Yet official evaluation improved V16 by +0.0044 through Iron only. This is now a positive Dream-RSI discovery node. Future search should distinguish:
- strict final-champion validation;
- limited low-radius online probes that add genuine hidden-test feedback to the discovery tree.

## Rules

1. Never overwrite frozen recipes or submission artifacts.
2. A leaderboard score belongs only to exact frozen bytes/hash.
3. Rejected online branches remain negative examples.
4. Local evaluation is screening evidence, not an official score prediction.
5. Successful online branches are preferred Dream-RSI replay parents.
6. A new version replaces V17 only after a higher official score.
