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
| V15 IMQ pair | official | 96.4431 | `work/greedy_parallel_v13_v15_20260924/` |
| V16 pressure cross-target | official | 96.4618 | `work/v16_pressure_cross_target_20260924/` |
| V17 bagged joint latent | official | 96.4662 | `work/v17_bagged_latent_20260925/` |
| V18D cross-lineage combo | official | 96.4723 | `work/v18d_cat_bag_combo_20260925/` |
| **V18E direction 1.5x** | **official / current best** | **96.4745** | `work/v18e_direction_1p5x_20260925/` |
| V18F direction 2.5x | probe / unscored | — | `work/v18f_direction_2p5x_20260925/` |

## Online direction evidence

Using alpha in `V17 + alpha*(V18D-V17)`:
- alpha=0.0: V17 score 96.4662, Iron 0.035305
- alpha=1.0: V18D score 96.4723, Iron 0.035183
- alpha=1.5: V18E score 96.4745, Iron 0.035140

The direction is still positive, but marginal gain is shrinking. V18F probes alpha=2.5 with the final remaining online evaluation opportunity.

## Rules
1. Do not overwrite frozen versions.
2. Official promotion only follows a higher official score.
3. V18F remains a probe until scored.
