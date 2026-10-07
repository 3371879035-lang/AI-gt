# Private full-data candidate exporter

This directory contains an implemented exporter, not yet five submitted models.
`READY.json` concerns source readiness only. A candidate is complete only when
its own `BUILD_STATUS.json` and `READY_SUBMISSION.json` say `READY_SUBMISSION`.
No full-data residual fit is performed by the engineering tests or input audit.

The two supplied recipes are preserved risk lines on the actual frozen T2
parent: `magnitude_time4` and `magnitude_dual12`. Their tree counts were selected
in their respective own-inner folds before any outer evaluation. The exporter
does not change tree counts, seed, target scope or mix in response to outer/test
results. They have not been demonstrated superior to C063, and no official
score or the score 96.5134 belongs to these candidates. V5's fold-selected outer
portfolio mixes different recipes and fallback; its average is not a full-data
deployment score for either individual exported recipe.

## Inputs and boundaries

The official training archive has 2754 rows and 22 fields with two positive
targets. The actual test archive is `official_test_features.npz`, not the absent
`official_test.npz`. It contains 322 rows, identifiers and fields, with no target
array. Three lawful 1836-FIT/918-query teacher artifacts supply 2754 two-target
OOF predictions. IDs, official feature/label values, exact one-time coverage,
complementary teacher FIT sets, archive hashes and teacher receipts are checked.
The full-test parent was fitted only on 2754 official training rows. Its frozen
model manifest and canonical sources are verified before use.

Teacher row exclusion is necessary but does not by itself prove that every
historical hyperparameter decision is statistically independent. The T2
architecture has historically reused training evidence; the development folds
have also been reused. No claim of a new untouched scientific confirmation is
made. Forest partition-versus-estimation honesty is conditional on the frozen
legal OOF base: upstream OOF teachers can have used other FIT truth across those
roles. This is not a proof of end-to-end GRF honesty or an absence of overfitting.
OOF teachers use 1836 rows whereas deployment uses 2754; distribution shift in
residuals remains a candidate risk.

## Commands

Use `D:\python\python.exe -X utf8 -B`. For each candidate, select an unused private
child build directory. The exporter rejects overwriting an existing build.

```powershell
& 'D:\python\python.exe' -X utf8 -B '.\export.py' audit
& 'D:\python\python.exe' -X utf8 -B '.\export.py' audit-parent
& 'D:\python\python.exe' -X utf8 -B '.\test_export.py'
& 'D:\python\python.exe' -X utf8 -B '.\export.py' prepare --candidate magnitude_time4 --build 'D:\AI+钢铁\research\bold_search_20261002\full_export_v7\builds\magnitude_time4'
& 'D:\python\python.exe' -X utf8 -B '.\export.py' train --build 'D:\AI+钢铁\research\bold_search_20261002\full_export_v7\builds\magnitude_time4'
& 'D:\python\python.exe' -X utf8 -B '.\export.py' infer --build 'D:\AI+钢铁\research\bold_search_20261002\full_export_v7\builds\magnitude_time4'
& 'D:\python\python.exe' -X utf8 -B '.\export.py' verify --build 'D:\AI+钢铁\research\bold_search_20261002\full_export_v7\builds\magnitude_time4'
```

Repeat using `magnitude_dual12` and a different child build. `prepare` freezes
source, recipe, training arrays, label-free test features, legal parent
reference and actual T2 models into a local private bundle. `train` really fits
the residual head on all 2754 lawful OOF rows, at the frozen number of trees,
without selection labels. It checks exact save/load predictions and exact
zero-head parent reproduction. `infer` executes the actual frozen T2 network
stack offline on test features, then checks the cached legal reference with
absolute tolerance 1e-8 and zero relative tolerance. That cache is a comparison
reference; the new head consumes the fresh parent inference. It exports 322
rows and a ZIP containing only `result.csv`.

`verify` runs a second fresh Python interpreter using the frozen build exporter,
sources, parent models and saved new head. It requires identical CSV and ZIP
hashes, valid IDs, positive finite values and complete training receipts. Only
then does it create `READY_SUBMISSION.json`. SHA checks fail closed; failed
commands create `FAILED_CLOSED.json` without claiming readiness. No official
evaluation answers or official score are read. No online inference is allowed.

## Future source plugin

`prepare --plugin-recipe locked_recipe.json --build ...` supports a self-contained
`create(config)` source with `fit(x,y,selection=None,fixed=steps,seed=seed)` and
`predict(x)` APIs. The locked JSON must include `candidate`, `config`,
`fixed_steps`, `seed`, `input_mode` (`official_only` or `official_plus_t2`),
`source_file`, `source_sha256`, `own_inner_result_file`,
`own_inner_result_sha256`, `recipe_selected_before_outer=true` and
`outer_or_test_tuning=false`. The supplied own-inner RESULT must actually have
`stage=inner`, the same structural config, matching source SHA and the same
`steps`. The caller audits the independent source and
FIT-only checkpoint provenance. Plugin contract validation is not scientific
promotion. A plugin must be self-contained; missing dependencies fail closed.
For `official_plus_t2`, its zero-step function must reproduce the supplied
parent exactly. `official_only` defaults to a 22-column input. A plugin may
explicitly declare `input_columns=24` when its API reserves two unused parent
slots; these slots are filled with NaN sentinels in training and inference,
never actual T2 values. Such a plugin must attest
`direct_origin_reads_baseline_slots=false`; no zero-step T2-parent equality is
required of an independently trained direct model. Actual frozen CP/TT direct
sources have been checked on tiny arrays with these NaN slots and altered
reserved-slot values, with unchanged predictions.

Only the new residual head or independent source model is cold-trained on
full FIT here. The T2 parent is historical frozen-model inference: its original
sources and prior 20-full-fit/audit evidence are separate provenance. This
exporter does not newly retrain those parent networks or rename existing
parent weights a new cold training experiment.

## Publication

Exporter source, tests, aggregate receipts and methodology may be published.
Builds contain row-level data, empirical residual support, trained weights and
predictions and must stay private. This code performs no Git operation, no
competition upload, no cloud launch and no intervention in another AI's work.
