# Actual dev0 engineering result — root review required

Status: ENGINEERING_PASS_PENDING_ROOT_REVIEW_NO_FORMAL_FREEZE. Immutable main/solver/copied stage loader were unchanged. Original worker.learning_calls was executed; worker.run was not executed. No daemon, controller, queue, Git or formal freeze operation occurred.

The complete19 original physical anchor reproduces stored W07 selection predictions with max Iron difference0 and Time difference2.84217e-14; numerical equality passes1e-8, although floating accumulation is not bitwise identical. Actual parameter counts are112480 backbone,4211 median_head,117109 total. All19/rank32 extraction on64 fit rows took3.1743s BODY and1.0933s head. Initial conservative two-stage estimates were546.7s/267.0s. Benchmark ran once; its immutable first report is ACTUAL_BENCHMARK_INITIAL.json.

| Arm | Internal zero Time MAE | Internal fitted Time MAE | Accepted stage | Actual smoke seconds | Certified solver iterations |
|---|---:|---:|---:|---:|---:|
| BODY |4.9899357689|5.0168238501|0|54.7116|25228|
| median head |4.9899357689|5.0631339365|0|36.0937|17844|

Both fitted corrections lose internal selection, so both actual refits serve the unchanged anchor. Their selected-fit Time MAE is3.7013264503s; refit-fit MAE is3.8047387499s. Curves also record the fitted penalized MAP objectives and full convergence certificates; those objectives contain the L2 term and must not be called unpenalized WMAPE. No ADMM iterate was exposed as an epoch/candidate. No numerical failure was reclassified as a selected negative.

Per authorization, one additional converged BODY fit-only model was constructed because both selections chose0. It uses the original selection fit1100 rows, fixed stage1, no query labels, and no outer scoring. beta L2=.0410107442. Its fit Time MAE3.6680747156s /WMAPE .02873332183 versus anchor-fit3.7013264503s is an in-fit reduction only. It is not independent benefit. This solve converged in25228 iterations under the unchanged certificate.

All three serialization checks — selected BODY refit, selected head refit and additional nonzero BODY fit-only — reproduced predictions bitwise in the same process and independent fresh Python processes (max difference0). Iron remained bitwise unchanged. Selected refit cold inputs contain official outer query X only; nonzero fit-only cold inputs contain authorized fit X only. Sources, checkpoints, fitted state and binding are serialized; canonical baseline models/runtime remain explicitly hash-bound external dependencies. Cold reports preserve complete bindings, dependency paths and model hashes.

The first storage reader safely rejected the actual NPZ y member because it is Fortran order. The failure is preserved in ACTUAL_ENGINEERING_ERROR_TARGET_LAYOUT.json. Only actual_smoke.py was repaired to read authorized train rows by storage-column offsets; benchmark was not repeated, and science sources were not changed. Outer targets were never decoded/materialized/indexed for actual values, passed to fit, saved, or scored. ZIP can internally decompress skipped bytes; it does not turn them into label arrays. The full y argument passed to original learning_calls is NaN on outer rows and actual labels only on train_idx; INTERNAL y[b] selects zero versus the sole converged solution.

Available RAM stayed at least9.5110GiB under callback checks, exceeding5GiB reserve. All numerical libraries were restricted to one thread, leaving at least2 cores. Both full stage pipelines used full fit arrays and all32 directions. The result proves measured compatibility and certified numerical/serving behavior. BODY usefulness remains unsupported by the internal comparison, and no outer/local score or official gain has been measured. This is not honest OOF; the parent already learned current-fit labels. No cross-fold coordinate alignment occurs.

Root should read actual_smoke.py, ACTUAL_SUMMARY.json, the two actual_smoke/arm/curves.json files, and all three COLD_REPORT.json files before considering any formal freeze. Both corrections were rejected internally; engineering success alone is not a reason to publish or tune rank/seed/penalty.
