# Parent provenance audit — 2026-10-05

This audit is read-only. It records why the first four self-Dream/GRPO runs are
not evidence against the current submitted parent.

## Finding

The four new runs used `D:\AI+钢铁4\research\dual_oof5_v1\remote_package\parents_w07`
as their matched parent. That capsule is explicitly marked `reference_kind:
research_reference`, `reference_is_T2: false`, and its iron is a V20Y fold-local
reference. It is not the E235 submitted champion.

The verified E235 yardstick is at
`D:\AI+钢铁1\HANDOVER_SUBMIT\02_code_materials\E235_DEV_YARDSTICK\E235_dev{0,1,2}.npz`.
Its README identifies each file as the real three-fold E235 incumbent prediction
and binds it to the same 689/688/688 validation rows. The corresponding E235
models and source ledger are under
`D:\AI+钢铁2\research\20261002_until22\artifacts\E235_WarmExpertSharpness__dev{0,1,2}`.
The recorded official E235 receipt is 96.5136 (iron WMAPE 0.035057, time WMAPE
0.034671), with no test labels or official feedback used for fitting.

## Consequence

The four runs remain valid demonstrations that their structures do not improve
the W07 research reference, but their outer gains cannot be used to reject a
structure relative to E235. The correct next experiment must regenerate the
E235 warm-parent predictions on each inner split from fit rows only, then run a
new model-led structural search against that parent. A full-fit or test-output
prediction is not a substitute for this capsule.

## Resource contract for the replacement run

The replacement run is fixed at 10 worker processes × 2 PyTorch intra-op
threads = 20 CPU threads. Outer labels are read only by the main scorer after
the policy and recipe are sealed. No ZIP is authorized unless all three outer
folds improve both iron and time WMAPE.
