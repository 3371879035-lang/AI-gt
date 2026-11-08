# Round 10: actual SAT reduction, MaxSAT rules, and structural model search

## Result and target

The requested targets remain local five-fold and three-fold score >= 96.5 and
official score >= 96.6. This round did **not** reach those targets. No official
submission was made. Read `results/round10_validation_metrics.json` for all six
development partitions and `results/round10_experiment_summary.json` for the
combined evidence. The original scored artifact is not replaced.

The retained research predictor is the R8 model plus a small latent-regime
correction with step 0.25. Its three-seed five-fold mean is 96.4281860603 and
three-fold mean is 96.4091737030. The corresponding R8 values are 96.4269828652
and 96.4083996907. These are reused development partitions, not an independent
dataset estimate. The larger combined candidate improves five-fold slightly
but regresses three-fold; it is not the retained predictor.

## What was implemented

- `sat_problem.py`, `sat_run.py`: finite signed coefficient/intercept search,
  guarded fixed-point arithmetic, bit-blast, actual <=3-literal CNF, and
  Glucose SAT solving. `sat_verify.py` independently checks saved assignments,
  all CNF clauses, decoded coefficients, integer thresholds and raw scores.
- `maxsat_rules.py`: actual RC2/Glucose weighted-MaxSAT selection of disjoint
  one-/two-condition correction regions. Because regions are globally disjoint,
  absolute-loss gains add exactly. Continuous constant fitting is eliminated
  by checking the two grid points surrounding the median before SAT selection.
- `generator_*`: coupled/SUR, conditional coupling, sparse and dense oblique
  nonlinear formula extensions, with train-fold-only feature selection/fitting.
- `structural_*`, `audit_*`: latent input regimes and truncation/grid states.
- `direct_*`: original-scale smooth absolute-error optimization, including an
  explicit inner-OOF-offset follow-up.

The new ETH papers' asymptotic algorithms were **not** implemented. Neither
successful SAT solving nor a weighted-MaxSAT optimum establishes a
subexponential runtime for this competition or a hidden-test score guarantee.

## Reproduce the saved predictor

Use Python 3.12 and the versions in `round10/requirements.txt`. From the archive
root (which also contains the previous `round8/` and `round9/` dependencies):

```bash
python -m pip install -r round10/requirements.txt
python round10/candidate10.py --predict-only --output replay.csv
python round10/verify10.py
```

The saved CSV has 548 rows with `sample_id`, `pred_tap_iron`,
`pred_tap_time_len`. It is a research candidate, not a submitted result.

To rebuild shared training-fold baseline caches and the fixed comparisons:

```bash
python round10/cache10.py --jobs 3
python round10/validate10.py --jobs 4
```

`validate10.py` resumes existing per-fold files. Move those existing confirmation
outputs aside if deliberately rerunning all fits. Configuration and step sizes
were frozen from five-fold seed 20261031 before inspecting the other five
round-ten partitions. Underlying R8 selection used prior development results.

The MaxSAT training offset in cross-validation is genuine inner-OOF baseline
prediction from the matching R9 outer training fold. Fitting a correction to
that table and scoring it on the same table is still a **training** diagnostic.
Only the outer held-out predictions measure the correction pipeline.

## SAT evidence scope

`results/sat/sat_summary.json` records:

- a 12-row nonzero SAT witness and a higher-threshold UNSAT instance, with
  independent enumeration confirming the latter;
- a 12-row, 16-bit coefficient encoding (encoding completed, not solved);
- a 128-row SAT witness that is the original baseline, so its score is not an
  improvement;
- the 2754-row numerical bit-blast encoding cancelled at a 90-second budget.
  Its complete variable/clause counts are unknown and it is not UNSAT.

The finite quantized SAT encoding uses conservative arithmetic guard bands.
SAT supplies a sufficient witness for the original-data threshold. UNSAT only
applies to the guarded finite problem, not all continuous models.

`maxsat_full.py` is a separate full-training fixed-pool diagnostic. Its
optimality scope is its 128 screened rules per target, fixed coefficients,
geometric disjointness, and cardinality limit. It is not a CV/test upper bound.
MaxSAT hard constraints use clauses of at most three literals; the weighted
objective is optimized by repeated SAT calls in RC2.

For integer gain scale S and at most q selected rules, an individual objective
value differs from the unrounded value by at most q/(2S); the optimizer's
worst-case unrounded-objective regret bound is q/S, before floating-point
arithmetic effects. The reports keep both scopes explicit.

## Archive contents

The checkpoint includes the prior R9 dependency tree, current source,
configuration, all experimental OOF arrays and summaries, actual CNF and
assignment evidence, fixed 24-fold confirmation results, the retained model
and prediction CSV. Reproducible fold-model caches and Python bytecode are
excluded. Solver wheels and temporary Library transfer helpers are excluded.

One initial large streamed model file was truncated; serialization now builds
the complete stream and publishes it atomically. The retained model passed
fresh-process prediction replay. See `results/verification.json` and the
separate archive restore verification for exact outcomes.
