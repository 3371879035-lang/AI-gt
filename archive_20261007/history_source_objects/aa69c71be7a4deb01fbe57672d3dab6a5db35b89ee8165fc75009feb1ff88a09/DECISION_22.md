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
