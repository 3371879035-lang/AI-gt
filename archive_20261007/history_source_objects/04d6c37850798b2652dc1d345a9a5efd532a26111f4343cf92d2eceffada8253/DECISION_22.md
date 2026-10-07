# 22:00 DECISION TABLE (2026-10-02) - submission order options
Rule reminder: 5 submissions/day, leaderboard LIVE, the LAST submission counts.

## Option A - measured escalation (recommended if you accept 3 slots)
1. nb10_s100_champ        (honest, 96.5142 exp)  -> measures the retraining-drift transfer
2. if receipt >= 96.5150: unc_s125_k175 (max greedy, exp 96.5199)
   if receipt 96.5140-96.5150: stack3_s125_k175 (96.5186)
   if receipt < 96.5140: stop escalating
3. last: re-submit the best-scoring ticket of the day (never end on a loser).

## Option B - all-in greedy (user's stated preference)
1. nb10_s100_champ        (floor/measurement)
2. stack3_s125_k175       (mid)
3. unc_s125_k175          (last = max expected 96.5199)
Downside: if the local-vs-official transfer is weak, the last ticket may score ~96.512-96.514.

## Option C - single ticket (if only one slot)
unc_s125_k175 (max expected under the greedy assumption) or nb10_s100_champ (honest floor).

## Files (all in D:\AI+钢铁1\DELIVER_22\) ... zip16 / expected
- unc_s125_k175      unc_greedy      15d2609681a86dc9   ~96.5199
- unc_s100_k175      unc_greedy      1f30bb8b6b594026   ~96.5190
- stack3_s125_k175   stack3_greedy   ba0ebcbef1a4f0ba   ~96.5186
- stack2_s125_k175   stack2_greedy   59bd622175605471   ~96.5186
- stack_s125_k175    stack_greedy    cb5a01448a571cee   ~96.5173
- bl18_w50_k175      bold_v18e       bf5ceae90a462065   ~96.5165
- greedy_s100_k175   greedy          b5960d8a7428f4b6   ~96.5160
- nb10_s100_champ    nb10_honest     399133feea6facb2   ~96.5142
- nb10_s100_k175     nb10_honest     88bdaa6b9952bfd1   ~96.5152

---

## ASSISTANT AUDIT NOTE (19:50, advisory only - supersedes the unc/s125 entries above)
- **Do not use any `unc_*` ticket in Options A/B/C.** Independent audit: claims reproduce but are same-sample only; honest refits collapse (no-ridge +0.377 s 0/30, stated ridge +0.278 s 0/30, matching-scale L1 held-out folds +0.044 s 1/3); maxshift 0.0764/0.0955. It is not a 96.5199 candidate.
- **Use s100, not s125.** Honest refits give no gain from the 1.25x overshoot (stack3 -0.07242 vs -0.07240; stack2 -0.07377 vs -0.07378); s125 only raises maxshift.
- Corrected order:
  - A: `nb10_s100_champ` -> if >=96.5150 `stack3_s100_k175` (or champ), if 96.5140-96.5150 `stack3_s100_champ`, if <96.5140 stop -> last resubmit best of day.
  - B: `nb10_s100_champ` -> `stack3_s100_champ` -> `stack3_s100_k175`/best of day.
  - C (single slot): `nb10_s100_champ` (clean transfer measurement) or, under the user's greedy instruction, `stack3_s100_k175`.
- Stack3/2 are still optimistic local estimates; the V18 family has the only known same-split official inversion, and iron k=1.75 is unproven. No auto-submission.
---

## 2026-10-03 00:20 URGENT UPDATE - ALL DELIVER_22 CANDIDATES OBSOLETE
- Official receipts: E235 = **96.5136** (new best, verified zip 010e0e6a...); E217 = 96.5084; our unc_s125_k175 = **96.4922** (official regression, local -0.1431 inverted).
- **Platform last-submission rule:** ensure the last submission is E235 (96.5136), not E217/unc. If needed re-submit verified E235 package; fallback W07b restore zip 7a73bdc3... = 96.5130.
- **Do not submit any greedy/stack/unc/nb10 ticket from DELIVER_22.** The local greedy ranking is inverted at the top.
- New direction (DIAGNOSIS_20261003): iron-column quantile/median retraining under >=18/20 repeated 80/20 splits (mean >=0.3 s/1.5%), and decorrelated time residual blends (corr<0.9, MAE <=W07+0.05 s, >=18/20). Official receipts are records only, never used for selection.
- All loops stopped; no auto-submission.
---

## 2026-10-03 01:20 DEEPDIVE DECISION UPDATE
- Iron arm and naive decorrelation arm are closed/falsified (see DEEPDIVE_IRON_DECORR_20261003.md). Do not restart them.
- Only optional probe: fresh-retrain family union ticket; if used, it must not be the last submission. Last submission must remain E235 96.5136 (verified).
- No auto-submission; all loops stopped.
---

## 2026-10-03 01:50 RETRAINPOOL TICKET WARNING
- New `求放过_RETRAINPOOL_...zip` (zip 452f39b2..., inner 183833b8...): 322 rows/iron byte-equal, OOF pool 4.6542 vs T2 4.6978, but deployment rms vs E235 = 0.663, above the 0.55 hard veto. Do not submit as a candidate; probe-only, never last. Last submission must remain E235 96.5136. No auto-submission.
---

## 2026-10-03 02:20 RETRAINPOOL PROBE UPDATE
- Four probes verified (322 rows, iron byte-equal, anchored to E235 mean). Best risk-adjusted: `RETRAINPOOL_W75` (local -0.0253, rms vs E235 0.166, zip e28bc3b1...). HALF rms 0.332; W25 0.497; base 0.663 (>0.55 hard reject). Use only as non-last day probes; last submission must remain E235 96.5136. No auto-submission.
---

## 2026-10-03 06:20 RETRAINPOOL_SPOUT UPDATE
- New aggressive probe `RETRAINPOOL_SPOUT` (zip e83ce2ef..., inner 2620b4bf...): 322 rows/iron byte-equal, anchored to E235, deployment rms vs E235 0.467; local gain -0.0557 vs T2loc, 3/3 folds positive, but spout1-only gain and spout2 routing is no-harm/no-gain. W75 remains the best risk-adjusted probe; SPOUT is higher variance. Never last; last submission must remain E235 96.5136. No auto-submission.
---

## 2026-10-03 12:50 SUBMIT_LIST + SCORING-RULE CHECK
- `SUBMIT_LIST_20261003.md` lists E235 + RETRAINPOOL probes with verified hashes. It says platform takes the highest score (no downside), conflicting with the earlier last-submission rule. Confirm the rule before submitting: if best-score, W75 is the top optional probe; if last-counts, E235 must be last. Cloud archive confirms C063 is mislabelled (true 96.5076) and no cloud model beats E235 96.5136. No auto-submission.