# Dream-RSI round-2 freeze index

| Version | Status | Score | Frozen location |
|---|---|---:|---|
| Historical pre-Dream-RSI V2 | official | 96.2534 | `work/round2_v2_20260922_96.2534/` |
| Dream-RSI-lite V2 | official | 96.3589 | `work/dreamrsi_round2_v2_20260922_96.3589/` |
| Dream-RSI-lite V3 time-surface | official | 96.3723 | `work/dreamrsi_round2_v3_20260923_candidate/` |
| Dream-RSI × RRSI-lite V4 | official / rejected branch | 96.3619 | `work/dreamrsi_rrsi_round2_v4_20260923_candidate/` |
| Dream-RSI × RRSI-v2 V5 clipping | official / rejected branch | 96.3690 | `work/dreamrsi_rrsi_v5_20260923_candidate/` |
| Dream-RSI × RRSI-v2 V6 latent-joint | official | 96.3848 | `work/dreamrsi_rrsi_v6_20260923_candidate/` |
| Dream-RSI × RRSI-v2 V7A SBCO | **official / current best** | **96.3936** | `work/rsi_tournament_20260923/V7A/` |
| Dream-RSI × MGM V7B latent-family | candidate / not submitted | — | `work/rsi_tournament_20260923/V7B/` |

## Current external leaderboard reference
User-provided official leaderboard screenshot on 2026-09-23 shows top score **96.4633**. This is recorded only as an externally demonstrated attainable score / research target; it is not used to infer hidden test labels. See `work/rsi_tournament_20260923/EXTERNAL_LEADERBOARD_20260923.md`.

## Tournament archive
- Full method report: `work/rsi_tournament_20260923/REPORT.md`
- Tournament summary: `work/rsi_tournament_20260923/TOURNAMENT_SUMMARY.csv`
- Rebuild code: `work/rsi_tournament_20260923/train_v7a_v7b.py`
- Model/data/artifact hashes: `work/rsi_tournament_20260923/MODEL_MANIFEST.json`
- Repro instructions: `work/rsi_tournament_20260923/REPRODUCE.md`
- Exact submission restore/verification: `work/rsi_tournament_20260923/restore_artifacts.py`

Rules:
1. Never overwrite frozen recipes or submission artifacts.
2. A leaderboard score belongs only to the exact frozen submission bytes.
3. Rejected online branches remain as negative examples.
4. Local evaluation is for screening; small local score differences are not treated as guaranteed online gains.
5. Successful online branches remain preferred replay parents for Dream-RSI.

## Parallel continuation candidates — 2026-09-23

| Version | Status | Score | Frozen location |
|---|---|---:|---|
| V8 additive-dual | candidate / unscored | — | `work/parallel_rsi_v8_20260923/` |
| V9 additive latent + enhanced Time | candidate / unscored | — | `work/parallel_rsi_v10_20260923/V9/` |
| **V10 additive-MGM joint** | **preferred candidate / unscored** | — | `work/parallel_rsi_v10_20260923/V10/` |

Exact ZIP bytes for V8/V9/V10 are stored as base64 in their archives and can be hash-verified before submission. V7A remains the official current best until a platform score exceeds 96.3936.

| V13 Matern32 joint | **official / current best** | **96.4345** | `work/greedy_parallel_v13_v15_20260924/` |
| V14 IMQ joint | candidate / unscored | — | `work/greedy_parallel_v13_v15_20260924/` |
| V15 IMQ pair | candidate / unscored | — | `work/greedy_parallel_v13_v15_20260924/` |

| V14 IMQ joint | **official / current best** | **96.4411** | `work/greedy_parallel_v13_v15_20260924/` |

| V15 IMQ + fuel_rate×all_quality | **official / current best** | **96.4431** | `work/greedy_parallel_v13_v15_20260924/` |

| V15 IMQ + fuel_rate×all_quality | **official / current best** | **96.4431** | `work/greedy_parallel_v13_v15_20260924/` |

| V15 IMQ + fuel_quality pair | **official / current best** | **96.4431** | `work/greedy_parallel_v13_v15_20260924/` |

| V16A air_speed delta | preferred candidate / unscored | — | `work/v16_air_speed_20260924/` |

| V15 IMQ + fuel_rate×all_quality | **official / current best** | **96.4431** | `work/greedy_parallel_v13_v15_20260924/` |
