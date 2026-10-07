# GAMI staged main review (2026-10-04)

## Scope

This review covers the frozen staged GAMI-like additive main arm `M`, its exact-state continuation from update 500 to 2000, and the matched log-coordinate arm `L`. Metrics are local own-inner metrics on the reused `repeat_f0_inner` development partition. They are not official scores and no hidden/test labels were used.

## Evidence

- M first segment (0..500): local own-inner score at update 500 = **93.9984655224**.
- M continuation (600..2000): best local own-inner score = **94.3230263368** at update 1750; update 2000 = **94.0673436023**.
- Audited same-FIT fullV16 reference = **96.3786235792**; therefore M continuation is lower by **2.0556** points at its best.
- Matched log-coordinate L improves over physical-additive M on the reused inner at each nonzero checkpoint: deltas +0.14995 (10), +0.12280 (25), +0.05218 (50), +0.29393 (100), +0.40604 (200), +0.44471 (350), +0.24305 (500). L best = **94.5420201483** at update 200, still **1.8366** below fullV16.
- M and L saved-point audits passed exact decoder/state/model+optimizer+RNG restoration checks. The audits do not reconstruct every training update.

## Decision

No submission candidate is justified. The additive M line and log-coordinate L line both remain materially below the strong fullV16 reference. The result supports log-coordinate optimization geometry as a useful diagnostic, but it does not establish official improvement or a generalization win. Legacy pair P/C training is not admitted: it would confound omitted interactions with an already weak main fit and has no evidence of closing the ~1.84-2.31 point gap. Preserve all source, freeze, continuation, audit, query prediction, and metric receipts; do not export a ZIP or claim an official score.

## Reproduction pointers

- `D:\AI+钢铁\research\cross_project_diagnosis_20261004\new_method_v1\continuation\metrics\SCORE.json`
- `D:\AI+钢铁\research\cross_project_diagnosis_20261004\new_method_v1\log_coordinate\metrics\SCORE.json`
- `D:\AI+钢铁\research\cross_project_diagnosis_20261004\new_method_v1\log_coordinate\ROOT_PAIRED_REVIEW.json`
- Archived remote package: `D:\AI+钢铁3\research\cross_project_diagnosis_20261004\deadline_0900\closed_project_verified.tar.gz` (SHA256 `1e525d61ec0c4cc602371ad7592ec84838f5838d8e467c534ac085f4f627ed30`).
