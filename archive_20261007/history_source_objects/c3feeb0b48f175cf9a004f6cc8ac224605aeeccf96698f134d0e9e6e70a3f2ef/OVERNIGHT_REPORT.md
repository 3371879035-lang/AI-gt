# Overnight research report

> LOCAL-ONLY COMPARISON: all deltas are paired dev-fold MAE differences (seconds) versus the local parent T2_dev_proxy on dev0/dev1/dev2. They are NOT comparable to any official score. Official receipts are recorded separately and must never be subtracted from local numbers.

finished: 2026-09-29 20:02:44

## official receipts (records only; NOT comparable to local numbers)
- T2_6seed 96.5116 | T1_4seed 96.5089 | ProductAugmented 96.5067 | R20_OOF5 96.5038 (user-reported, never subtracted)

best candidate: greedy_pool_r1
best deltas: [-0.021387148243353946, -0.01577517461384725, -0.0037237372319251544]

frozen artifacts: [
 {
  "name": "T5_best_r400",
  "members": 12,
  "kit": "Z:\\research\\overnight_a3\\T5_best_r400_kit",
  "zip": "Z:\\求放过_T5_best_r400_322_submission.zip",
  "kit_verify": false,
  "zip_sha256": "fbf774bbb7df131a7c9ba8314ee934feaa213ef3d95dd54bc1456ee2a709ea25"
 }
]

## notes
- history: Z:\research\overnight_a3\history.jsonl
- pool cache: Z:\research\overnight_a3\pool
- the frozen T2 parent was never modified; no competition upload was performed.