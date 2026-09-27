# Leaderboard Trajectory Critic — 2026-09-25

## Purpose

Use exact historical leaderboard submissions as a third critic in addition to local OOF/fresh-partition evidence and Dream-RSI/RRSI search history.

This critic is **not** a hidden-label estimator and its numeric score predictions are not calibrated forecasts. It is used to detect whether a new prediction vector resembles historically successful or failed directions.

## Exact scored history used

Global distance model:
- V2 96.2534
- V7A 96.3936
- V15 96.4431
- V16 96.4618
- V17 96.4662
- V18A 96.4599
- V18D 96.4723
- V18E 96.4745

Recent-regime model uses V15 through V18E only.

Distances are computed on all 322×2 prediction values after separate global scaling for Iron and Time. An RBF kernel bandwidth is selected by leave-one-version-out error.

## Calibration warning

The global 8-version kernel surrogate has leave-one-version-out RMSE about **0.0531 score points** because the early versions are far from the current local regime.

The recent V15→V18E surrogate has leave-one-out RMSE about **0.00837 score points**.

Therefore values such as 96.47436 below are ranking diagnostics, **not expected official scores**. Differences of a few thousandths are much smaller than surrogate error.

## V19A versus V19B

Recent-regime proxy:
- V19A: about **96.47277**
- V19B: about **96.47436**

Global 8-version proxy:
- V19A: about **96.47282**
- V19B: about **96.47431**

Iron direction cosine versus the successful V17→V18D update:
- V19A: **-0.5231**
- V19B: **+0.2051**

Iron direction cosine versus the failed V17→V18A update:
- V19A: **+0.2136**
- V19B: **+0.0684**

Interpretation: V19A's new Iron block substantially reverses a direction that was already confirmed online as beneficial, while V19B's small Iron propagation is weakly aligned with that successful direction. This is only directional evidence; orthogonal components remain unobserved by historical leaderboard feedback.

## V19B additional validation

V19B was selected after V19A, so post-selection bias is explicit.

Its core alternative Time branch uses:
- reverse SVR: c=.35, epsilon=.008, C=3, gamma=.25
- spout/global pressure P-spline
- equal average of the two raw Time predictions
- 10% blend into V18E Time
- c=.35 propagation of the resulting Time ratio into Iron

Fixed-rule results:
- audit A mean gain: about +0.00084 for the R676+spout prop=.35 combination
- audit B mean gain: about +0.00202
- newly opened audit C (seed 260925827) mean gain: about +0.00095
- A+B+C pooled mean: about **+0.00127**
- positive folds: **10/15**
- worst fold: about **-0.00509**

The new audit C split was not used to design R676 or the spout model, but all partitions still reuse the same 2,754 historical rows, so this is not independent external evidence.

## Decision

V18E remains the official champion.

V19A remains an unscored research candidate but is no longer the preferred final-shot probe.

**V19B_time_alt_trajectory_probe** is the preferred current candidate because:
1. it leaves the successful V18E Iron surface almost intact;
2. it attacks the under-improved Time target;
3. it remains positive across A/B and the newly opened C partition;
4. its induced Iron movement is not anti-aligned with the known V17→V18D online success direction;
5. both recent and global trajectory surrogates rank it above V19A.

No claim is made that V19B will beat 96.4745.
