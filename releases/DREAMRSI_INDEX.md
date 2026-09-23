# Dream-RSI round-2 freeze index

This index exists to prevent version/score confusion during the long competition cycle.

| Version | Status | Score | Frozen location |
|---|---|---:|---|
| Historical pre-Dream-RSI V2 | official | 96.2534 | `work/round2_v2_20260922_96.2534/` |
| Dream-RSI-lite V2 | **official** | **96.3589** | `work/dreamrsi_round2_v2_20260922_96.3589/` |
| Dream-RSI-lite V3 time-surface | **official / current best** | **96.3723** | `work/dreamrsi_round2_v3_20260923_candidate/` |
| Dream-RSI × RRSI-lite V4 | **official / rejected branch** | **96.3619** | `work/dreamrsi_rrsi_round2_v4_20260923_candidate/` |
| Dream-RSI × RRSI-v2 V5 clipping | **official / rejected branch** | **96.3690** | `work/dreamrsi_rrsi_v5_20260923_candidate/` |
| V6 aggressive search / fixed Local Board | **research only / no submission** | — | `work/v6_search_20260923/` |

Rules:

1. Never overwrite a frozen model recipe or submission artifact.
2. A leaderboard score belongs only to the exact result/submission bytes recorded in that version.
3. Candidate versions remain explicitly marked unsubmitted until the platform result arrives; after scoring, status metadata may be promoted while the frozen model/submission bytes remain unchanged.
4. Keep feature sets, model parameters, seeds, environment versions, result CSV, validation evidence, and hashes together.
5. Rejected online branches remain preserved as negative examples for future RRSI evaluation.
6. Once a vault is opened for a candidate, that vault is retired and may not be reused to tune descendants.
