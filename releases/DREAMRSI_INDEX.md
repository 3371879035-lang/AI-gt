# Dream-RSI round-2 freeze index

Updated 2026-09-26. Current machine pointer: [CURRENT_BEST.json](../CURRENT_BEST.json).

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
| V18E direction 1.5x | official / previous best | 96.4745 | `work/v18e_direction_1p5x_20260925/` |
| V18F direction 2.5x | withdrawn / unsubmitted | — | `work/v18f_direction_2p5x_20260925/` |
| V19A new direction | official | 96.4751 | `work/v19a_new_direction_combo_20260925/` |
| V19B original Time probe | unscored / retained | — | `work/v19b_time_alt_trajectory_20260925/` |
| V19A Iron + V18E Time | official / previous best | 96.4769 | `work/v19a_iron_v18e_time_20260926/` |
| Leaf latent Iron probe | official / not promoted | 96.4759 | `work/structural_depth_20260926/` |
| V20X dual extrapolation | official / not promoted | 96.4731 | receipt in `work/v20y_final_20260926/OFFICIAL_SCORE.json` |
| **V20Y Iron extrapolation + V18E Time** | **official / current best** | **96.4786** | **`work/v20y_final_20260926/`** |

## V20Y reproducibility

Actual source, trained model, exact submission and standalone code-model ZIP are now stored in the private repository, not merely attachment fingerprints. Start at [V20Y README](../work/v20y_final_20260926/README.md).

[Independent GitHub Actions run 36237770251](https://github.com/3371879035-lang/AI-gt/actions/runs/36237770251) completed successfully: cold training, separate-process prediction, numerical reproduction, 15 tests and native binary archiving. Max absolute difference from the scored CSV: 3.0002e-10. Numeric tolerance1e-8; exact original CSV/ZIP separately retained, not claimed identical to newly retrained output bytes.

## Do not conflate the two extrapolation directions

Old direction was `V17 + alpha*(V18D-V17)`; V18F was withdrawn.
V20Y instead uses `I_V18E + 2.5*(I_V19A-I_V18E)` and unchanged V18E Time.
V20X had the same Iron but amplified V19B Time; its Time loss erased the Iron gain. The original V19B itself remains unscored.

Decreasing error at finitely many coefficients does not establish the derivative at the last coefficient or guarantee larger coefficients improve. This official small gain does not certify a new structural model or a large local-CV improvement.

## Rules

1. Do not overwrite frozen versions.
2. Scores are user-reported official receipts; local scores do not replace the official pointer.
3. Distinguish model inference, cold retraining, and restoring an archived CSV.
4. Preserve failed and unexecuted status. An unsubmitted proposal is not an observed failure.
5. Final competition paperwork and reviewer acceptance are separate from code-model reproduction.
