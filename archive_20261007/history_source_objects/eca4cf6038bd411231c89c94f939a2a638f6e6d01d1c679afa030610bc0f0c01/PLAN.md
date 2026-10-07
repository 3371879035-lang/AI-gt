# V2 independent candidate study — 2026-09-22

Purpose: retrain our prior algorithm families on the newly provided synthetic_round2_v2 data, without DeepSeek source/predictions, V1 targets, old weights or external training data. User explicitly delegates model choices and inline execution; no further approval round.

## Frozen boundaries
- Read ONLY the two new ZIPs for model data. Filter CSV members by exact V2 ID prefixes, not filename suffixes. Keep original values and labels; never join V1/initial-round data.
- 2754 labelled V2 samples; 322 unlabelled V2 samples; 21 numeric inputs plus port. No ID input, no invented time.
- Source-code reuse of B5PC/B6 is allowed; no old fitted state.
- Read dictionary V2. Physics transforms are proxies, not missing real furnace measurements. No hard target equations.
- Use 80% development / 20% confirmation split (seed2026092207, stratified by spout), 5fold development seed2026092208. The full dataset was previously examined in this project; confirmation is protected during THIS selection, not a new independent dataset.
- Fit all transforms on each fold's training part. Early epoch selection uses only an INNER split and then refits; no outer-label early stopping.
- Compare fixed old-style stumps, modern trees, structure, physics, predictive coding, smooth regressions, and small neural/attention candidates. Save exact config before results.
- Freeze per-target best and at most four-model convex L1 blend from development OOF BEFORE confirmation. Report OOF blending score as selection score, not unbiased evaluation.
- Independently repeat 5fold development for top selected components using a new split/seed; do not call repetitions independent samples.
- Confirmation evaluates the frozen recipe and prespecified family representatives once. Do not adapt recipe to confirmation or official feedback.
- Final candidates refit only on new labelled data. Test features only transform; do not fit on them. No automatic submission.

## Tasks
1. Audit sources, dictionary, mixed versions. Unit-test and implement V2 loader/output gate.
2. Reuse old PC/physics code; add V2 model factory and finite candidate configurations, test on small fixtures.
3. Run development CV, save models/predictions/failures/resources. Freeze choices.
4. Repeated CV and confirmation; record pairwise WMAPE, confidence intervals with limitations.
5. Full refit/export; load/reproduce every published candidate; independently recalculate metrics and validate IDs, raw hashes and no label edits.
6. Package code/model/config/predictions/reports; raw competition CSV not bundled in public artifact, artifacts confidential.

## Implementation rulings before results
- Neural candidates use fixed 160/80 training epochs, no early stopping. Thus there is no inner-validation reuse for neural epoch selection in this implementation.
- Reuse source files learnerclean.py and physics.py from prior B6; import no old model objects or prediction CSVs.
- Added eight explicitly documented development-informed candidates BEFORE confirmation, see ADDENDUM_RESIDUAL.md.
- Internal verification script is not third-party review; unavailable reviewer tools are not simulated.
- Initial console listing attempted first row of empty V1 result_template.csv and stopped; loader now deliberately ignores empty old template. No training affected.
- Dictionary reader initially lacked directory write permission; fixed permissions of this new workspace only, then read V2 workbook successfully. Source ZIPs unchanged.
