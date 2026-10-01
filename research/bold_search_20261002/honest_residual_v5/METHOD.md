# Honest empirical residual distributions over actual T2

The v4 actual fourteen-job audit found only a mixed +0.0001713314 mean local
score change. dev0 contributes +0.0013960223, dev1 selects the exact parent, and
dev2 loses 0.0008820279: its Time improvement is outweighed by Iron damage.
The fixed random tangent priors shrink their marginal-likelihood amplitude
from 0.025 toward 0.007. Their training gains are also tiny. This is not the
earlier deep-network training-99/validation-95 pattern and does not justify
larger layers or another seed rotation.

This new mechanism changes the function family to adaptive tree neighborhoods
and the prediction functional to an empirical conditional median of the
**original-unit T2 OOF residual**. Each tree receives a FIT-only 80% subsample,
split into disjoint partition and estimation halves. A bounded depth-four tree
uses only partition labels. Its leaf distribution uses only the other half's
residual labels. Empty/small estimation leaves back off to an ancestor using
feature coverage alone. Forest leaf weights form one weighted residual CDF;
its median supplies the additive correction. Averaging leaf medians is not
used. Time-only and dual routes use separate outcome partitions. The original
T2 two-column mean remains an exact step-zero control.

The ideas are informed by the authors' [GRF algorithm reference](https://grf-labs.github.io/grf/REFERENCE.html),
[quantile-forest documentation](https://grf-labs.github.io/grf/reference/quantile_forest.html),
and [Generalized Random Forests paper](https://arxiv.org/abs/1610.01271).
This Python implementation borrows honesty and conditional-distribution
estimation; it does not reproduce GRF's quantile-specific split score,
asymptotic variance estimation, or full algorithm. It downloads no data or
weights and does not require R or an added package.

The recent-history source scan covered model, method, proposal, and review
files in `research/bold_search_20261002` and `research/aggressive_origin_20261002`.
No implemented honest median forest was found. Old ExtraTrees baselines are
not claimed equivalent: this route keeps the actual T2 OOF mean, separates
split truth from leaf-estimation truth, and predicts residual distributions.
The bounded scan does not establish absence from every old archive.

## API and frozen protocol

`create(cfg).fit(x, y, selection=None, fixed=None, seed=0)` returns `steps`,
`curves`, and metadata. `x` has 24 fields: 22 official features and lawful
two-target T2 predictions provided by the audited caller. `predict(x)` returns
positive finite two-target arrays. The model never opens datasets, teachers,
IDs, or caches and cannot itself verify baseline provenance.

At most 32 trees per outcome are trained, on one CPU thread. Checkpoints are
0, 4, 8, ..., 32 (plus a final nonmultiple fixed count). Selection labels only
choose a forest-count checkpoint; they never choose tree thresholds, leaf
distributions, or preprocessing. With `fixed` set, selection is physically
ignored, even when malformed, and exactly that tree count is trained. Full
refit must use the frozen count and audited all-2754 row-excluding OOF means.
Query means must come from a T2 teacher fitted only on that run's FIT rows.

The positivity floor is 5% of the minimum positive FIT target. This feature
guard does not access query truth. Models contain empirical FIT support and
must not be published with row-level data. Source and aggregate evidence may
be published separately. Scores remain local; these reused folds are not an
independent fresh holdout, and no improvement or official score is promised.

Recommended ordered configs are exact T2 control, honest Time residual, and
honest dual residual. A meaningful negative result should change mechanism,
not trigger tree-count, seed, or depth sweeps.
