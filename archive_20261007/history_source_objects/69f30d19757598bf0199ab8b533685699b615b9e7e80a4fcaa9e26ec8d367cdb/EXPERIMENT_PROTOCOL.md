# Exact replay protocol and limits

From this directory create data/ and copy the original official CSVs from ../round2_v2_20260922_96.2534/data/. Do not run a new search inside a frozen archive directory; make a new working copy.

All first-round configs are exactly candidates.specs(); all second-round configs are exactly additive.specs(). To restore grids in a new copy before looking at results:

```bash
mkdir -p docs data
cp ../round2_v2_20260922_96.2534/data/*.csv data/
PYTHONPATH=code python -c "import json,candidates,additive; from pathlib import Path; Path('docs/candidates_frozen.json').write_text(json.dumps(candidates.specs(),indent=2)); Path('docs/additive_frozen.json').write_text(json.dumps(additive.specs(),indent=2))"
python code/run_baselines.py --stage screen --seed 2026092381 --workers 4
python code/run_candidates.py --stage screen --workers 4
python code/run_additive.py --stage screen --workers 4
python code/summarize.py screen
```

First-round finalists: latent_I_depth3 weight .5; latent_I_spline weight .5; krr_0_g0.008_a0.03 weight .25; krr_0_g0.03_a0.3 weight .25; oof_stack_0_d3 weight .25; oof_correction_a100 weight .5. Repeat partition seed 2026092382, five folds. Do not reselect after looking at repeat results.

Second-round frozen finalists: addk_t0_g1_a0.3_p0 weight .5, addk_t1_g1_a0.03_p0.25 weight .5. Repeat partition seed 2026092383. Their combination was predeclared before this repeat run, and both use original V7A predictions.

Actual first-round repeat mean score changes against V7A:
- depth-3 latent +0.005841 (5/5; worst +0.000905)
- spline latent +0.004175 (4/5; worst -0.004811)
- OOF correction +0.002055 (5/5; worst +0.000400)
- OOF stack +0.002417 (4/5; worst -0.003359)
- isotropic KRR gamma .008 alpha .03: -0.003248 (2/5)
- isotropic KRR gamma .03 alpha .3: -0.003390 (2/5)

Actual second-round repeat means:
- Time additive kernel +0.022715 (5/5)
- Iron additive kernel +0.015908 (5/5)
- both combined +0.038623 (5/5), pooled score gain +0.038561.

OOF stacking fits inner three-fold complete ancestor predictors using only the outer training rows. All 10 saved outer-fold inner-ID traces were checked. Inner base models used one seed, final outer base models three seeds: this training-size/ensemble mismatch remains a limitation.

All 2754 rows were historically exposed to prior research. New partitions are not new untouched data. These comparisons are exploratory/conditional stability checks, NOT unbiased estimates of the performance of an adaptively selected search algorithm. No evaluator was selected to force the official V2-V7A ranking. No hidden test labels or label probing were used.
