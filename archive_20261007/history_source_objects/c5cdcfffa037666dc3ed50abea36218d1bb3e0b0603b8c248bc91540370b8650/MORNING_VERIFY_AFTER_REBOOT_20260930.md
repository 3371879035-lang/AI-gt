# MORNING VERIFICATION AFTER REBOOT - 2026-09-30 13:05 (assistant)

## 0. Execution state
- Host rebooted at 12:52:52. Z: was not mapped; I mapped `Z:` to `D:\AI+钢铁1` with `subst` (non-destructive) so the hard-coded `Z:\` paths could be read.
- No python/pythonw research process is alive. I did not restart any line.
- I did not submit, freeze, delete, or modify any zip, kit, ledger, READY.md, or threshold.

## 1. Verdict
- 0 valid gate passes. S5 is reached.
- Freeze = NO. Nothing submitted. T2 = time 0.034711 / score 96.5116 stands.
- Same augmentation family is plateaued below S4's -0.05 s bar; recommend switching mechanism.
- The fourth zip (T2_W07) does NOT encode the recipe claimed in the status line (see section 4). If the user later authorises one official receipt, rebuild it first.

## 2. Baseline verification
- `driver/_common.py`: `parent_t[va] = mean(time predictions of six base seeds 260927/28/31/32/33/34)` over dev0/dev1/dev2. Independent recomputation matched exactly (`max|diff| = 0.0`) on the 2065 finite rows.
- `overnight_rs/iron_ledger.jsonl`: 21 records = 12 proxy `baseline="hgb"` with `gate=true` + 9 true-parent `baseline="v20y_pipeline"` with `gate=false`. The 12 proxy records are VOID under S3; the true-parent records are all positive (degradation), min +1.148e-4, max +0.1304.
- `t2_deep`, `t2_sweep`, `t2_grid`, `t2_grid2`: baseline is the true six-seed parent above.
- `t2dd2`/`t2dd3`: baseline is `P = w*MDV2 + (1-w)*mean(six base seeds)`; at w=0.7 this is the reconstructed T2 composition. This is still a real local parent, not the HGB proxy.
- `time_kernel`, `time_reparam`, `cross_target`, `famA`, `dream_loop/absolute`, `dream_loop/squared`, `newpool`: 0 gate-true records.

## 3. Every gate=True record: gate + level
| ledger | lines | gate=True | baseline actually used | best local delta | level field | reconstructed level (max per partition / mean of partition shifts) |
|---|---:|---:|---|---:|---|---|
| iron_ledger | 21 | 12 | proxy `hgb` (12), true parent (9, gate=false) | -3.435e-5 proxy | absent | n/a (proxy records VOID) |
| t2_deep_ledger | 4 | 4 | true six-seed parent | -0.029640 s | absent | add12: 0.035493 / +0.000663 s |
| t2_sweep_ledger | 10 | 9 | true six-seed parent | -0.031297 s | absent | k23_mae: 0.043836 / +0.000445 s |
| t2_grid_ledger | 50 | 47 | true six-seed parent | -0.023839 s | absent | a0.5_k12_mae: 0.026620 / +0.000500 s |
| t2_grid2_ledger | 132 | 0 | true six-seed parent | -0.027417 s (sel) / -0.028923 s (test) | absent | a0.6_k12_mae: 0.031944 / +0.000601 s |
| t2dd2_ledger | 135 | 31 | reconstructed parent P | -0.031007 s | absent | mdvA_w0.7_a0.5_k16: 0.052357 / +0.000375 s |
| t2dd3_ledger | 72 | 0 | reconstructed parent P | -0.047008 s | present | best has level=0.059776 > 0.01 |
| time_kernel_ledger | 3 | 0 | true six-seed parent | +0.018606 s | absent | n/a |
| time_ledger | 34 | 0 | true six-seed parent | +0.001301 s | present | n/a |
| time_reparam_ledger | 6 | 0 | -- | +0.130491 s | present | n/a |
| cross_target / famA | 2 / 12 | 0 | -- | +0.010879 / +0.053407 s | absent | n/a |
| dream absolute / squared | 38 / 41 | 0 | own models | +2.462596 / +2.362912 s | present (~0.6) | n/a |
| newpool eval_ledger | 8 | 0 | -- | -0.001678 s | absent | n/a |

Notes:
- The `level` field is absent in the four t2 augmentation gates and in t2dd2, so their own ledgers cannot certify invariant #3.
- I reconstructed the level predicate used by `t2dd3.py`: `max over held-out partitions of |mean(candidate - parent)|`. My reconstruction reproduces t2dd3's recorded `level=0.059776` for `w0.80_a0.5_k23_robust` exactly. Applying the same predicate to the w=0.7 family best gives 0.052357 > 0.01 -> it would have been `gate=False` even if the level field had been written.
- If invariant #3 is read only as a pooled mean over all partitions, the t2 augmentation families pass level (means ~4e-4..7e-4 s), but they still fail S4's magnitude and partition count. The stricter per-partition reading is the one implemented by t2dd3 and is the safer one.

## 4. Integrity flag: T2_W07 kit does not encode the advertised recipe
- `build_t2_w07.py:19`: `base6 = [m for m in mem if m["tag"] == "base"]`. The source `members.json` has 7 tag="base" entries (the six canonical seeds plus 260975), not six.
- `build_t2_w07.py:36,39`: it iterates `pick + base6` and assigns `role="pool16" if m in pick else "base6"`. Base members already present in `pick` are therefore promoted to `pool16`; their appended duplicates also become `pool16`.
- Actual kit `members.json`: `pool16=20`, `base6=3` (base6 = seeds 260928, 260932, 260933); the advertised target is `pool16=16`, `base6=6`.
- The kit's `code/assemble.py` reproduces `research/t2_w07/va.csv`, `vb.csv`, and the zip's `result.csv` byte-for-byte (all sha256 `21d95fdf7813b0b3b1915c8685d231a8b7b7b78597df2a7b099f98b6d943cdb2`). So the assembly is self-consistent, but it assembles the wrong model definitions.
- Actual vs intended (top-16 pick + canonical six base seeds): mean|Δ| = 0.023942 s, max|Δ| = 0.133928 s over the 322 rows. Intended raw mean shift = -0.035962 s; actual raw mean shift = -0.021817 s. Both are globally level-centred to the T2 reference.
- Therefore the fourth zip cannot be used as an official-receipt test of `mdvA_w0.7_a0.5_k16`. Its true family effect is not the -0.031007 s claimed.
- The same class of bug exists in `T2_A06_kit`: actual `pool12=14`, `base6=5` (intended 12/6); actual vs intended mean|Δ| = 0.020597 s, max|Δ| = 0.157322 s.
- I left all four zips and kits untouched.

## 5. Arithmetic
- Best local delta: -0.031007 s (mdvA_w0.7_a0.5_k16, 9/10 + 9/10 + 9/10). S4 bar is <= -0.05 s; candidate reaches 62% of the required magnitude, short by 0.018993 s.
- Partition requirement: S4 requires 15/15; the best observed is 27/30 (3x10 scheme) or 14/15 (10+5 scheme); no candidate reaches 15/15.
- WMAPE/score conversion using RECEIPTS' fitted V-law (`Δtime_wmape = 0.001055*s`, `score = 100 - 50*(wmape_iron+wmape_time)`): -0.031007 s -> Δwmape ~= -3.27e-5 -> best-case +0.0016 score; the -0.05 s bar corresponds to ~+0.0026 score. Because the effect is shape-only, A4's receipt says the transfer is ~0, so the expected official gain is ~0, not +1.55.
- Official champion arithmetic: T2 = 100 - 50*(0.035057 + 0.034711) = 96.5116.

## 6. Decision and next step
- S4 -> log only: freeze = NO; do not submit. T2 stands.
- The only user-authorised exception would be ONE official receipt to test transfer. The current W07 zip is not eligible as-is; a corrected kit is required first.
- Recommended mechanism switch (S6) rather than another parameterisation:
  1. new base structure / new information under the six-seed ProductAugmented pipeline (different mechanism, highest priors for real movement);
  2. pre-committed untested cell: cross-fold-consistent shape candidate with |t| >= 2 (one official receipt only after explicit user authorisation);
  3. process fix: require a recorded per-partition level predicate in all future t2 gate ledgers and rebuild W07/A06 correctly before any receipt.

Nothing was submitted, frozen, deleted, or started.
