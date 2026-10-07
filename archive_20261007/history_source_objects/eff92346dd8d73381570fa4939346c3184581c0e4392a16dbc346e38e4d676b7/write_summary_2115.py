import time
from pathlib import Path
Z = Path("Z:/")
summary = """# LIVE SUMMARY - 2026-10-01 21:15 (22:00 submission shortlist)

Official anchor: T2 = 96.5116 | current best receipt = T2W07b 96.5130 (local sel -0.0310, disp 0.0524).

## 22:00 shortlist (all QA: 322 rows / ids / iron byte-equal / only result.csv)
See Z:\\SUBMIT_20261001_22.md for full sha256 + recommendation.

| ticket | disp | sel | total | exp A | exp B | zip16 | inner16 |
|---|---|---|---|---|---|---|---|
| ld_w76a47k29 | 0.0499 | -0.04089 | -0.01917 | 0.00190 | 0.00154 | f5f26dccb72413e3 | cf1f26c78e564e0a |
| ld_w80a45k29 | 0.0513 | -0.04693 | -0.01879 | 0.00218 | 0.00151 | 96bb1420078457a4 | e327988d03aa7457 |
| ld_w78a45k29 | 0.0495 | -0.04347 | -0.01872 | 0.00202 | 0.00150 | 53d30ba64a638156 | 6819681d893da092 |
| ld_combo6 | 0.0498 | -0.04293 | -0.01895 | 0.00199 | 0.00152 | b50ff57dc9f13b19 | 47240019c009d712 |
| ld_w74a48k29 | 0.0491 | -0.03805 | -0.01913 | 0.00177 | 0.00154 | a853997339a1a9cb | f38aad055ecf1489 |
| ld_w72a50k29 | 0.0496 | -0.03532 | -0.01884 | 0.00164 | 0.00151 | 281ff335de8684f3 | 667f92e3c6bacd15 |
| w74a45k16_robust (trusted) | 0.0492 | -0.03517 | -0.01625 | 0.00163 | 0.00130 | 1ac785c7ac7e7aae | 3c437422ea476ceb |
| balanced_w70a40k24 (trusted) | 0.0384 | -0.03020 | -0.01600 | 0.00140 | 0.00128 | 51b1981b26d4356c | 1baa93fe7c64e70e |
| rally_w67_a28_k26_mae (trusted) | 0.0257 | -0.02322 | -0.01223 | 0.00108 | 0.00098 | 950ade2e5c5f1230 | 74f41bb388509a52 |
| ld_w85a40k29 (stretch) | 0.0494 | -0.05287 | -0.01555 | 0.00245 | 0.00125 | be08b77cf8d33e9a | 0ee59c89241cec81 |

Expected-gain models calibrated on the W07b receipt (n=1 -> +-0.0005):
  A = 0.0464*|sel| (shape-only),  B = 0.0803*|sel+db| (conservative, counts base-mixture shift).
Expected official: 96.5131 (B, core) .. 96.5136 (A, core); stretch 96.5129..96.5141. Current best 96.5130.

Recipe validation: rebuilding w0.74/a0.45/k16/mean/robust gives inner sha256 3c437422... = byte-identical to
the already-received trusted ticket; verified_eval reproduces W07b (sel -0.0310 vs -0.0302 recorded, disp 0.0524 vs 0.0522).
All ladder configs are 6/6 seeds negative (sel varies only +-0.0002 across seeds -> the gain is a stable property of the members,
not of the partition).

## Running now (all in D:\\AI+钢铁1, deadline 2026-10-02 10:00)
- loop2 (PID 40776): random search w .68-.78 / a .35-.52 / k {16,20,24,29}; ledger research\\loop2_ledger.jsonl
- loop3 (PID 33464): small-w region; ledger research\\loop3_ledger.jsonl
- loop4 (new, PID see logs): criterion min(gainA,gainB), disp<=0.050, builds a ticket only on real improvement (>=2e-4);
  ledger research\\loop4_ledger.jsonl, log logs\\loop4.out.txt
- dense5.json (2520 configs, wider grid w<=0.86) + dense5_rank.json (ledgers + trusted) for offline ranking.

## Still forbidden / void
- FORBIDDEN: 求放过_mix_hub10 / mix_hub20 (deployment mismatch), any 求放过_multi_* (void evaluator).
- iron extrapolation (k=3.5 receipt negative), PC+Attention, cross-target time, dream engine worlds (0/35 at seed-6 gate).
"""
Z.joinpath("SUMMARY_LIVE.md").write_text(summary, encoding="utf-8")
inbox = "[%s] 22:00 SHORTLIST READY: 10 QA-passed tickets in D:\\AI+钢铁1 (see Z:\\SUBMIT_20261001_22.md).\n" % time.strftime("%m-%d %H:%M")
inbox += "  core: ld_w76a47k29(zip f5f26dcc..) / ld_w80a45k29(96bb1420..) / ld_w78a45k29(53d30ba6..) / ld_combo6(b50ff57d..) / ld_w74a48k29(a8539973..) / ld_w72a50k29(281ff335..)\n"
inbox += "  trusted: w74a45k16_robust(1ac785c7..) / balanced_w70a40k24(51b1981b..) / rally_w67_a28_k26_mae(950ade2e..)\n"
inbox += "  stretch: ld_w85a40k29(be08b77c..).  Recipe validated bit-exactly against the received W07b ticket (inner 3c437422..).\n"
inbox += "  expected official 96.5131..96.5136 (current best 96.5130); platform keeps the best score -> submit as a batch.\n"
with Z.joinpath("INBOX_FOR_ASSISTANT.md").open("a", encoding="utf-8") as fh:
    fh.write(inbox)
print(summary[:200])
print("SUMMARY_LIVE.md + INBOX updated")