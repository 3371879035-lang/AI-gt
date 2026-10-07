# DEEP DIVE: iron arm + decorrelation arm (2026-10-03)

All numbers are LOCAL, on the verified protocol rows (2065 rows covered by dev0/dev1/dev2),
paired against the same-row parent. No official score is used as a fitting input. Nothing was
built for submission and nothing was submitted.

--------------------------------------------------------------------------------
## ARM 1 - IRON: CLOSED (the "biggest lever" claim is FALSIFIED)

### 1.1 The incumbent is far stronger than anything we can train at matched budget
Parent = champion iron column (OOF on each dev fold, same 1376/1377-row training budget):

  fold   parent MAE   WMAPE     bias
  dev0     20.3162    0.037700   -0.628
  dev1     20.0863    0.037425   -2.198
  dev2     19.7692    0.037035   +0.700

Fresh models trained on the SAME rows (7 fresh runs per fold):

  model        dev0            dev1            dev2          verdict
  cat_mae     24.32 (+4.01)   24.40 (+4.32)   24.03 (+4.26)  best fresh, still -20%
  lgb_l1      25.60 (+5.28)   25.22 (+5.13)   25.58 (+5.81)  worse
  hgb_l1      26.30 (+5.98)   25.70 (+5.62)   25.93 (+6.16)  worse
  et_l1       33.66 (+13.35)  34.49 (+14.41)  35.10 (+15.33) far worse
  knn25       54.30 (+33.99)  54.87 (+34.79)  56.95 (+37.18) useless

Every blend HURTS (best case = w=0.7*parent+0.3*cat):
  dev0 +0.55 s, dev1 +0.52 s, dev2 +0.57 s.  w=0.5 and w=0.3 are worse still.

### 1.2 No usable level correction
Cross-fold test: apply fold i's median residual shift to fold j:
  +0.285 -> dev1 +0.003 / dev2 -0.007 ; -0.155 -> dev0 +0.002 / dev2 +0.005 ;
  +1.250 -> dev0 +0.012 / dev1 +0.039 ;   (best single move -0.023, i.e. noise)
Signs flip, magnitudes <=0.04 s => no reliable iron level fix. (Contrast: time level is worth
0.053 score per 1 s, which is why time level-neutralisation mattered.)

### 1.3 Noise-floor probe (feature-space near-neighbour pairs, extrapolated to distance->0)
  iron: E|dy| -> 27.7 at d->0  => sigma ~ 24.5 => crude median-MAE floor ~ 19.6 s
  time: E|dy| ->  8.3 at d->0  => sigma ~  7.3 => crude median-MAE floor ~  5.9 s
The time number is ABOVE the achieved error (4.65), so this estimator over-estimates the floor;
read it as a loose upper bound only. For iron it says the incumbent (20.2 s) is within ~3% of a
loose bound => even in the best case only ~3% (0.05 score) is theoretically available.

### 1.4 Retraining the whole pipeline does NOT produce an iron column
All fresh full-model pipelines (cfgpool x60, newpool2 x29, newpool3 x7, newpool4 x7, xpool x24,
rndpool x60) emit the SAME iron column: mean|d| = 91.6313 vs the champion iron (they emit the
training-set constant median). => the frozen champion iron column must be reused in any candidate.

VERDICT: iron is closed. There is no reachable gain: the incumbent beats every model we can build
by ~20%, no blend helps, no level shift exists, and even the loose theoretical bound leaves <=3%.

--------------------------------------------------------------------------------
## ARM 2 - DECORRELATION: no partner exists (measured, not assumed)

### 2.1 The strong family is internally saturated
29 kit experts, OOF on 2065 rows:
  residual correlation: min 0.9289, mean 0.9707, max 0.9908
  MAE: best single 4.7245 | all-29 mean 4.7039 | all-29 median 4.7050 | MDV 4.7721 | M6 4.7415
  best (least-correlated) pair 50/50: gain <= 0.009 s
=> averaging the existing family is worth 0.02-0.04 s and is already fully exploited.

### 2.2 Fresh structurally different models are decorrelated but too weak
Trained on the same 1376/1377 rows:
  candidate   MAE vs M6 parent        residual corr vs parent
  cat_mae     +1.90 / +2.15 / +4.26   +0.64 / +0.67 / +0.83
  lgb_l1      +2.45 / +2.69 / +5.81   +0.59 / +0.63 / +0.78
  hgb_l1      +2.61 / +3.01 / +6.16   +0.58 / +0.62 / +0.76
  et_l1       +5.02 / +5.28 / +15.33  +0.42 / +0.50 / +0.55
  knn25      +14.91 / +16.01 / +37.18 +0.23 / +0.22 / +0.35
Blends with the parent at w=0.9/0.8 give -0.026..+0.002 on dev0 but +0.021..+0.042 on dev1:
sign flips across folds, magnitude +/-0.03 s => no gain.

=> The (strength, decorrelation) frontier does not reach the profitable region:
   strong partners are rho>=0.93; decorrelated partners are >=40% worse.

--------------------------------------------------------------------------------
## THE ONE REAL FINDING: fresh RETRAINED base pools (honest OOF, NO weight fitting)

Families (equal-weight mean of all seeds in the family), same 2065 OOF rows:

  family              N seeds   MAE      vs T2 (4.6978)
  cfgpool c8             12    4.6578     -0.0400
  rndpool (trust)         5    4.6655     -0.0323
  newpool2 d16           17    4.6686     -0.0292
  newpool4 loop8          3    4.6681     -0.0296
  UNION of 4 families    37    4.6564     -0.0414
  best blend 0.75*T2+0.25*UNION  4.6493   -0.0485
  (reference: M6 4.7415, MEM-mean 4.7039, MDV 4.7721)

Per-fold vs T2: dev1 -0.067, dev2 -0.064, dev0 +0.011  (2 of 3 folds positive)
Residual corr with M6 = +0.98  => this is NOT a new error source; it is a stronger version of the
same signal (fresh training runs in the current environment).

Honest expectation for a deployment built from this union (iron frozen, level-neutralised to T2):
  local -0.041 s => dWMAPE -3.2e-4 => +0.016 score IF the local gain transfers 1:1.
  Historical transfer for this class: W07b-class small changes ~20% (+0.003); shape-stack class
  (|local| >= 0.025 s): 0/6 official. Retrain-class precedent (T1 -> T2): +0.0022..+0.0027.
  => expectation -0.003 .. +0.010, median ~ +0.002. Not a "sure thing"; a probe, not a win.

--------------------------------------------------------------------------------
## RECOMMENDATION
1. Do NOT spend further time on iron (closed) or on the naive decorrelation search (closed).
2. If a submission slot is worth spending: submit the fresh-retrained-union ticket as a DAY PROBE
   (aggressive, cheap, information-bearing), then make sure the LAST submission of the day is
   E235 (96.5136). Never leave the probe as the day's last submission.
3. Local evidence is now exhausted as an arbiter: all 2065 OOF rows have been used for selection
   across ~100 configs / ~700 runs. Only the official leaderboard can still inform us.