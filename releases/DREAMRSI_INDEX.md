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
| **V16 pressure decomposition + cross-target** | **official / current best** | **96.4618** | `work/v16_pressure_cross_target_20260924/` |

## Current best

V16 is the only current-best pointer. Exact official metrics:

- Iron WMAPE: `0.035393`
- Time WMAPE: `0.035371`
- Score: **96.4618**
- exact ZIP SHA-256: `97f28dafef6590a55ba8466ed869187e053c651cc0e63329980ef808466c3219`
- exact CSV SHA-256: `d58c73ff0979067b80ab97d028776b1860c22d663efd078e6f0f1dfa58005bbd`

Reproduction entry:

`work/v16_pressure_cross_target_20260924/final_repro/README.md`

Cold-start reconstruction from official data was audited to max absolute prediction difference ≈ `1.0e-10`.

## Reproduction correction learned at V16 freeze

The submitted V15 IMQ basis used center quantiles from **0.04 to 0.96**. Earlier notes used 0.05–0.95 and therefore could not exactly reconstruct V15 Iron. The corrected V15 ancestry is frozen in the V16 reproduction code.

## Rules

1. Never overwrite frozen recipes or submission artifacts.
2. A leaderboard score belongs only to the exact frozen submission bytes/hash.
3. Rejected online branches remain negative examples.
4. Local evaluation is screening evidence, not an official score prediction.
5. Successful online branches are preferred Dream-RSI replay parents.
6. A new version replaces V16 as current best only after a higher official score.
