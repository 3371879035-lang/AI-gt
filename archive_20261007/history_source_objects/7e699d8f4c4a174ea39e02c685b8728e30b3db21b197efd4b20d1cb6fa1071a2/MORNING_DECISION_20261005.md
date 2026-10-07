# MORNING DECISION — executed against Z:\MORNING_PLAN.md (run 2026-10-05)

## Checklist step 1-2 — baseline & level-shift verification (the plan's gate)

### (a) Is the baseline the TRUE parent or a weak proxy?
The iron arm is now scored against the **true parent**, not a proxy and not the champion reference:
the incumbent iron column (the one that scored iron WMAPE 0.035057 in the 96.5136 receipt) is reproduced
by the offline kit (`user_requested_E235/MODEL_REPRODUCTION`, manifest sha256 all match, `helper.w07`),
and its **OOF** counterpart for all 2754 train rows is `Z:\research\iron_w07_oof.npy`.

| fold | sum|y| (iron) | our recomputed WMAPE_iron | codex recorded | match |
|---|---|---|---|---|---|
| dev0 | 371294.5 | 0.0377001102 | 0.0377001102 | exact (<1e-12) |
| dev1 | 369252.1 | 0.0374253508 | 0.0374253508 | exact |
| dev2 | 367255.4 | 0.0370347683 | 0.0370347683 | exact |

=> baseline verified: TRUE parent (w07 iron), coverage exactly-once OOF, 3 disjoint folds 689/688/688.

### (b) Level shift vs the officially-scored column (invariant: <= 0.01 s)
| candidate | time mean | shift vs E235 shipped | rms|d| | max|d| | iron shift |
|---|---|---|---|---|---|
| DUO141 | 126.247831 | **-4.79e-07 s** | 0.5875 | 1.7462 | 0.0 (byte-identical) |
| R10 | 126.247831 | **-4.79e-07 s** | 0.5875 | 1.7462 | mean-aligned, max|d| 2.29 |

=> invariant satisfied by construction (every ticket is level-aligned to the E235 mean 126.24783052173914).

## Checklist step 3 — S1..S4 verdicts (arithmetic in seconds AND score units)

* **S1/S2 (iron arm, true parent): NO PASS.** Best *deployable* iron mechanism = 141-pool-feature TabPFN
  low-skew, blended at w=0.10 into the incumbent: 3/3 folds positive
  (dev0 +0.00061, dev1 +0.00539, dev2 +0.00284 pts; mean **+0.00295 pts** <- that is ~0.000031 WMAPE_iron).
  Small but 3/3-consistent -> recorded as signal, not a gate pass.
* **S4 (time kernel, stricter bar): NO PASS.** Full partner re-weighting sweep (TabPFN 2.5/3.5/low-skew/small/
  quantiles/ctxfull, TabICL, TabDPT, XGB, dev1+dev2, aligned protocol) adds at most **+0.0002 pts** beyond the
  current DUO141 recipe => the mechanism is saturated; freeze.

## Falsified in this session (so they are not re-run)
1. `iron7/xf_*` and `iron5/xpool` ("+0.013..0.014 pts, 3/3 folds") are a **train/valid feature mismatch**
   (train rows: in-sample CatBoost time feature; valid rows: out-of-sample pool feature). Not deployable. Rejected.
2. `MODEL_BOTH_141` iron column is **worse on 3/3 folds** vs the true parent
   (dMAE +0.6133/+0.1583/+0.2513 -> score **-0.0317 pts** mean). Earlier "+0.06" was a self-comparison artefact. Retracted.
3. Honest v3.5 iron variant (feature = w07 OOF time): dev0 negative for every w -> dead.
4. Time partners are exhausted; expanding the pool (141->181 experts) was already shown to be saturated (+0.0012).

## Deliverables produced (never auto-submitted)
* `求放过_R10_bf_tap_predict_round2.zip` — zip sha256 4fc52f6d0a79763ba0a612eb2882fc2d734a2ea585e9c587b422235870cb46d2
  inner result.csv sha256 bc0b88a6b86f6ce0f9d8172f88efc658a566f71a305ad4cc1cd840d916d898a2
  iron = 0.90 * incumbent + 0.10 * (141-pool-feature stack, level-aligned); time = DUO141 column.
  Expected local gain vs the official-best column: +0.0029 (iron) +0.0017 (time) ~ **+0.005 pts**.
  Deterministic: two independent builds -> identical zip hash.
* `求放过_DUO141_bf_tap_predict_round2.zip` — zip 89577759326a3600fde3f3d60b1ecbdf290c6b9f286463780b453e0999823721
  inner f57764c7a7635faa337f35953afdc7074b2093b15ea5ddce8359e60c455fc2b3 (iron byte-identical to the 96.5136 column).

## Next mechanisms (priors)
1. Iron stacking with OOF *time* features, honest (in flight: lowskew/small/quantiles, 6 jobs) — P(+0.005, 3/3) ~ 0.25
2. Iron 2-feature OOF stack (w07 OOF + pool-OOF) on the 2065 covered rows, level-aligned test features — P ~ 0.20
3. Time: a genuinely different base structure (kernel/GP or per-spout renormalised pool), not reweighting — P ~ 0.15