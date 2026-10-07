# READY (updated 2026-10-01 01:05)

## Official state
- **NEW BEST: T2W07b = 96.5130** (iron 0.035057 / time 0.034684) - user-reported receipt, +0.0014 vs T2 (96.5116).
- iron k=3.5 tickets: 96.5127 / 96.5114 (iron 0.035062, slightly worse) -> iron extrapolation STOPPED.
- narrow_c41 96.5067, deep_c238 96.4990 -> regressed, consistent with the four-level gate.

## Best UNSUBMITTED candidate (needs explicit user authorisation)
- w=0.74, alpha=0.45, k=16, robust selection, global-mean neutralised.
- shape (sel/conf/test) = -0.0352 / -0.0359 / -0.0346 ; per-partition dispersion 0.0492
  -> strictly better than W07b on BOTH axes (W07b: -0.0302, 0.0522).
- file: D:\AI+钢铁1\求放过_w74a45k16_robust_bf_tap_predict_round2.zip
  zip sha256 1ac785c7ac7e7aae... ; inner result.csv sha256 3c437422ea476ceb...
- conservative alternative: 求放过_safe_a4k20_...zip (dispersion 0.0402, shape -0.0302, zip fe691d7ecfddb8b1...)
- expected official: +0.0015 .. +0.0025 if the measured 21% transfer ratio holds.

## Gate status (honest)
- 0 candidates satisfy the strict "per-partition level < 0.01" predicate.
- BUT the official receipts show per-partition dispersion up to ~0.05 still transfers (W07b, +0.0014);
  only 0.081 (narrow) and 0.178 (deep) failed. The predicate was too strict; the binding constraint is the
  GLOBAL mean shift, which all frozen tickets neutralise by construction.
- Nothing has been submitted automatically.

## Tonight falsified (do not retry)
PC+Attention integrated member (+0.88..+1.40 s) | cross-target TIME (+0.057 s) | iron bagging (+14..17%)
| iron k=3.5 extrapolation (official negative) | Dream-RSI engine 443 worlds (0/35 at 4th level)
| member-subset optimisation (dispersion rose) | w>=0.76 (dispersion 0.060..0.063)

## Files for the morning
Z:\research\MORNING_20261001.md | Z:\research\fine_sweep.json | Z:\research\fine2.json
Z:\logs\subset_opt.out.txt | Z:\logs\pcD_*.out.txt | Z:\RECEIPTS.md
GitHub: commit 26f1fff (morning summary), 64284d4/7bf1a3a/6931a3a (trace), 0e1b759 (T2 package)

## ⛔ DO-NOT-SUBMIT（2026-10-01 15:0x 增补）
- `求放过_mix_hub10_bf_tap_predict_round2.zip` (zip ba83c840…) 与
  `求放过_mix_hub20_bf_tap_predict_round2.zip` (zip d10cdc5d…)  **作废**：
  折上验证的 huber 形状尺度为 0.56~0.63 s、部署全量成员 0.77 s，
  而这两张票相对 T2 的平均差异实测 2.12 s / 4.22 s（理论应只多 ~0.07 s），
  说明部署组装与已验证 recipe 不是同一个东西（成员排序/缓存对齐嫌疑，未定位）。
- 结论：混合线（pool-aug + beta*huber）**仅通过折上验证，部署端未通过一致性检查 → 不提交**。

## ✅ 可信交付清单（均已 QA：322 行 / 铁列逐字节 / 全局均值归零 / 只含 result.csv）
| tier | file | shape | disp | calibrated expectation |
|---|---|---|---|---|
| safest | 求放过_rally_w67_a28_k26_mae_…zip (950ade2e…) | -0.0232 | 0.0257 | +0.0011 |
| balanced | 求放过_balanced_w70a40k24_…zip (51b1981b…) | -0.0302 | 0.0384 | +0.0014 |
| aggressive | 求放过_w74a45k16_robust_…zip (1ac785c7…) | -0.0352 | 0.0492 | +0.0016 |
(reference: W07b, official +0.0014, shape -0.0302, disp 0.0522)

## ⛔ 循环实现作废（2026-10-01 16:20 自检发现）
- `multi_loop.py` 的自检（w0.70/α0.40/k20/robust）给出 **sel −0.0597 / disp 0.0963**，
  而已验证实现（safe_sweep/fine2）对同一配置给出 **sel −0.0302 / disp 0.0384**（差 2.0×/2.5×）。
- 因此：`multi_ledger.jsonl` 的全部排名、`SUMMARY_LIVE.md` 中 multi 部分的 frontier、
  以及任何由该循环自动生成的 `求放过_multi_*.zip` **一律不可信，不得提交**。
- 可信清单仍为三张已验证票（rally / balanced / w74a45k16）。
- 根因未定位（候选构造/成员选择看来等价，但结果差异显著；疑在 MEM 或 MDV 的对齐）。

---

## 2026-10-03 UPDATE (00:20) - OFFICIAL BEST IS E235 96.5136; DELIVER_22 OBSOLETE
- Official: E235 96.5136 (iron 0.035057/time 0.034671, verified zip 010e0e6a...) > W07b 96.5130 > T2 96.5116. E217 96.5084. Our unc_s125_k175 96.4922 (local -0.1431 inverted).
- Ensure the platform's LAST submission is E235 (or better). Fallback W07b restore zip 7a73bdc3... = 96.5130. Do not submit any DELIVER_22 greedy/stack/unc/nb10 ticket.
- New direction: iron-column quantile retraining (>=18/20 repeated 80/20, mean >=0.3 s/1.5%); time only decorrelated residual blends (corr<0.9, MAE <=W07+0.05 s, >=18/20). See DIAGNOSIS_20261003.md.
- All loops stopped; no auto-submission.