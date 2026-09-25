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
| **V18D cross-lineage combo** | **official / current best** | **96.4723** | `work/v18d_cat_bag_combo_20260925/` |

## Current best
V18D: Iron `0.035183`, Time `0.035371`, score **96.4723**.

V18D is a successful cross-lineage composition node: a q06 bootstrap-IMQ latent replacement and an orthogonal CatBoost-MAE latent correction were combined before either child was separately scored online.

## Replay lesson
Do not equate the strict champion gate with the online-probe gate. When structurally distinct descendants have complementary local evidence and small perturbation radius, Dream-RSI may test a composition directly. RRSI still guards final promotion and reproducibility.

## Rules
1. Never overwrite frozen recipes/artifacts.
2. Official score belongs only to exact bytes/hash.
3. V18D replaces V17 only because its official score is higher.
4. New versions replace V18D only after a higher official score.
