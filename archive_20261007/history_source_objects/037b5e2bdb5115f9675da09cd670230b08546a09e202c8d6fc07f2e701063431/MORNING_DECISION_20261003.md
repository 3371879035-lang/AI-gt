# MORNING DECISION 2026-10-03 (executed per Z:\MORNING_PLAN.md)

Operator: assistant (no daemons running, nothing submitted by me). Plan was pre-registered 2026-09-30;
this run re-executes its checklist on the CURRENT state and updates the invariants where today's
official receipts falsify them.

--------------------------------------------------------------------------------
## 1. BASELINE VERIFICATION (checklist step 2a)

### 1.1 Local evaluation harness still reproduces recorded numbers
`python verified_eval.py` self-check (w0.70 a0.40 k20 mean):
    sel  -0.03020   (recorded -0.0302)   EXACT MATCH
    test -0.02990
    disp  0.0402    (recorded  0.0384)   +0.0018 DISCREPANCY -> noted, not blocking
=> data loading, dev0/1/2 fold caches, MDV/M6 reconstruction, 30-partition protocol all intact.

### 1.2 Official receipt arithmetic re-derived (score = 100*(1-(Wi+Wt)/2))
    ProductAugmented  (0.035057,0.034810) -> 96.5067  OK
    T1                (0.035057,0.034766) -> 96.5089  OK
    T2                (0.035057,0.034711) -> 96.5116  OK   <- old champion
    W07b (T2W07b)     (0.035057,0.034684) -> 96.5130  OK
    C063_Bilinear     (0.035057,0.034791) -> 96.5076  OK
    E217              (0.035057,0.034776) -> 96.5084  OK
    E235              (0.035057,0.034671) -> 96.5136  OK   <-- CURRENT BEST (user receipt 10-03)
    T5_union29        (0.035057,0.034763) -> 96.5090  OK
    T5_union29med     (0.035057,0.034789) -> 96.5077  OK
    T5_A4_final       (0.035057,0.034732) -> 96.5106  OK
    unc_s125_k175     (0.035066,0.035090) -> 96.4922  OK
No transcription error in the receipt log.

### 1.3 Deployment artifacts verified from bytes
All 10 candidate ZIPs: exactly 322 rows, sample_id order identical to T2, header
`sample_id,pred_tap_iron,pred_tap_time_len`. Iron column byte-identical to T2 for
W07b/E235/E217/C063 (max|d iron| = 0.000000). E235/E217 ZIP hashes match the codex
receipt manifest `OFFICIAL_RECEIPTS_20261003.json` exactly.

--------------------------------------------------------------------------------
## 2. LEVEL-SHIFT VERIFICATION (checklist step 2b + invariant #3 audit)

Per-row deviation of each deployed time column vs T2 (322 rows), with its official delta:

  candidate         meanD(s)   mean|D|     rmsD   max|D|   d_WMAPE     d_score
  ProductAugmented   +0.0943    0.1332    0.1709    0.724  +0.000099   -0.0050
  T5_A4_final        -0.0254    0.1023    0.1467    0.690  +0.000021   -0.0011
  T5_union29         +0.0728    0.1359    0.1742    0.687  +0.000052   -0.0026
  T5_union29med      +0.0542    0.1261    0.1635    0.622  +0.000078   -0.0039
  W07b (T2W07b)      -0.0000    0.1905    0.2509    0.948  -0.000027   +0.0013
  ironk3.5xW07b      -0.0000    0.1905    0.2509    0.948  -0.000027   +0.0013  (iron only, 0.035062)
  C063_Bilinear      -0.0050    0.1934    0.2561    0.878  +0.000080   -0.0040
  E235 (best)        -0.1260    0.3078    0.4071    2.084  -0.000040   +0.0020
  E217               -0.3807    0.4228    0.5199    1.546  +0.000065   -0.0033
  unc_s125_k175      +0.0000    0.5708    0.7308    2.904  +0.000379   -0.0190

### 2.1 INVARIANT #3 IS FALSIFIED -- must be replaced
Old rule: "mean level shift vs local parent > 0.01 s -> auto-reject".
  * V-shape law (dW = 0.001055*|mean shift|, fitted 09-29 on 5 manual-shift points) still holds
    on that family: A4 resid +0.0003, union29 +0.0012, union29med -0.0010, ProductAugmented 0.0000.
  * It FAILS on model-generated redistributions (same parent, new model):
      E235 mean shift -0.126 s : V-law predicted -0.0066 score, actual +0.0020 (+0.0086 resid)
      E217 mean shift -0.381 s : V-law predicted -0.0201 score, actual -0.0033 (+0.0168 resid)
      unc  mean shift  0.000 s : V-law predicted  0.0000 score, actual -0.0190 (-0.0189 resid)
  * Correlation across the 10 points: |mean shift| vs d_score  = +0.108  (useless)
                                      rms deviation vs d_score = -0.652  (real risk meter)
NEW RULE #3 (replaces the 0.01 s veto):
    the veto quantity is the per-row deviation rms vs the parent, not the mean shift.
    <=0.26 s rms : 2 wins / 2 losses (W07b +0.0013, C063 -0.0040) -> coin flip
    0.30-0.42 rms: E235 +0.0020, E217 -0.0033 -> coin flip, magnitude ~0.003
    >=0.55 rms  : 0/1 wins, -0.0190  -> do not deploy a redistributor of this size
    (a uniform mean shift remains separately penalised at 0.053 score/s).

### 2.2 Fold-screen transfer record (invariant #4 confirmed and extended)
Local dMAE vs matched parent, then official result:
    W07b -0.017 -> +0.0014   PASS
    E235 +0.002 -> +0.0020   PASS (noise-scale local delta)
    C063 +0.001 -> -0.0040   FAIL
    T5_union29 -0.038 -> -0.0026 FAIL
    T5_union29med -0.037 -> -0.0039 FAIL
    T5_A4 -0.025 -> -0.0011  FAIL
    unc_s125_k175 -0.143 -> -0.0194 FAIL (worst)
  => |local dMAE| >= 0.025 s : 0 wins / 5 attempts. 6th at -0.143.
  => fold screens have now failed to transfer 6/6 times; the two positive receipts both came
     from changes whose local delta was <=0.02 s.

--------------------------------------------------------------------------------
## 3. DECISION (checklist steps 3-4): 0 valid gate passes -> S5

### 3.1 Gate=True records audited (per plan S3)
12 gate=True records exist, ALL in Z:\research\overnight_rs\iron_ledger.jsonl, ALL with
  "baseline": "hgb" (the WEAK proxy), gains 1.5e-5..3.4e-5 WMAPE.
The SAME arms rerun against the TRUE parent ("baseline": "v20y_pipeline") are gate=false with
sel_mean POSITIVE (worse than parent): +7.3e-5 .. +1.3e-3 WMAPE  (= -0.004 .. -0.065 score).
=> S3 applies: not a real iron pass. The bagged-RBF iron-correction family is DEAD on the true parent.
t2_deep / t2_grid / t2_sweep gate=true records carry no baseline field (pre-plan sweeps, superseded).
time_kernel and time_reparam: gate=false (0/30 or magnitude < S4 bar) -> rejected.
=> 0 gate passes. Champion kept. No freeze, no submission.

### 3.2 CONTINUE / SWITCH / FREEZE
* FREEZE (kill, do not restart): greedy / stack1-3 / unc / optuna-recipe / RSI-loop families.
  Reason: 0/6 official transfers; the best local ticket (unc -0.1431 s) was the worst official
  ticket (-0.0194); optuna best did not replicate (4.6547 vs c8 4.6518); Dream-RSI 0/35 promoted.
  Their entire value was fold-fitting.
* DO NOT FREEZE: the frozen lineage itself (T2 -> W07b -> E235). It still delivered two
  small positive receipts and it owns the current best.
* SWITCH to (pre-registered, unchanged science, no auto-submit):
  A. IRON ARM (highest value, only unexhausted lever): 50% of the score, untouched since 09-27,
     WMAPE frozen at 0.035057 in EVERY receipt of both workspaces. The old bagged-RBF correction
     is dead (3.1); the new hypothesis must be a different iron mechanism (conditional-quantile /
     residual model on the frozen column), judged by fresh grouped 20x(80/20) repeats:
     ship-candidate only if >=18/20 partitions beat the frozen column AND mean gain >=0.3 s (1.5%).
     Prior: ~15% within the remaining window.
  B. DECORRELATION ARM (time): any new predictor must have corr(residual vs W07) < 0.9 while
     MAE <= W07 + 0.05 s; a 50/50 blend then earns variance reduction that transfers. The 29
     existing experts are ~0.97+ correlated, which is the real reason 700 runs did not move.
     Prior: ~10%.
  C. (optional, expensive) codex's route C: a genuinely new base structure - only if a full refit
     fits in the remaining window. Prior: ~10%.
* Hard rules carried forward: never auto-submit; last submission must be the best artifact
  (currently E235 96.5136); any candidate with |local dMAE| >= 0.025 s or rms deviation >= 0.55 s
  is rejected before it is considered.

--------------------------------------------------------------------------------
## 4. WHAT WAS FALSIFIED (this cycle)
1. Level-shift veto (invariant #3) as written: falsified by E235 (mean shift -0.126 s, official +0.0020).
2. "Fold-pass is not enough" (invariant #4): now 6/6 failures; strengthened.
3. Iron correction on the frozen strong parent: falsified (all true-parent gates false, positive delta).
4. Time kernel / reparameterisation (log/quantile): falsified (gate false; shape deltas 0.02-0.57 s, 0/30 folds).
5. Local-maxima search over ~70 tickets: falsified as a selection procedure (-0.019 for the max).
6. 96.5134 leaderboard identity: still unknown; superseded by E235 96.5136 (receipt-bound).

## 5. STATUS / HANDOFF
- Current verified champion: E235, 96.5136 (zip 010e0e6a..., csv 0208ac20...), iron 0.035057, time 0.034671.
- Leaderboard last screenshot: #1 96.5361, #2 96.5272, #5 96.5181. Gap 0.0225 = 50*(dWi+dWt)
  => needs 1.3% relative error reduction on iron OR time (or a split).
- Nothing of mine is running. Nothing submitted by me. Next action requires user go-ahead.
--------------------------------------------------------------------------------
## 6. LEGACY "TRUSTED" TICKETS (re-graded under today's evidence)
Z:\READY.md lists three QA'd tickets (rally w67a28k26 / balanced w70a40k24 / w74a45k16_robust) with
calibrated expectations +0.0011 / +0.0014 / +0.0016 and dispersion 0.0257 / 0.0384 / 0.0492.
Re-grade: they belong to the SAME shape-stack family whose max member (unc) officially inverted, and
the "21% transfer ratio" they were priced from rests on a single point (W07b, local -0.017 -> +0.0014).
Their dispersion 0.0384-0.0492 is in the zone where official outcomes have been -0.0040 (C063, 0.256 rms)
and -0.0026..-0.0039 (union29/med, which were the SAME protocol's earlier outputs at dispersion ~0.05).
=> Their honest expectation is now 0.0 +/- 0.004, i.e. NOT better than holding E235. They may still be
used as day-probes ONLY if a submission slot would otherwise go unused, and never as the last submission.
Status: retained, demoted, not recommended.
