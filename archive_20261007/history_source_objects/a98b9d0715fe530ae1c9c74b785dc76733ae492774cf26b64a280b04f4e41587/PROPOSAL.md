# Differentiable oblivious routing origin

This is a from-scratch adaptation of NODE's decision-table representation, not
the complete author implementation or a pretrained TabPFN model. Primary source:
https://arxiv.org/html/1909.06312 sections 3.1--3.3. Selector entmax has alpha 1.5;
the threshold comparison is entmax([value,0]). The Cartesian product of depth
comparisons weights trainable leaf responses. Depth-shared selectors and
thresholds implement an oblivious table, not an unconstrained binary tree.

There are 32 tables of depth 3, fixed before official-data training. A paired
fixed-routing control initializes identical tables and trains leaves only.
Learned routing jointly trains selectors, thresholds, positive scales, leaves.
The hierarchical branch has 16 tables per layer (32 total), with all original
fields and preceding table outputs available at layer 2. Different parameter
counts caused by added state coordinates are recorded rather than called equal
capacity. Hierarchical branches are exposed only after actual inner feedback.

Preprocessing uses 99 FIT-only quantiles and a normal-score transform. Threshold
and scale initialization uses FIT features only. This differs from the author's
full quantile-transform/QHAdam/checkpoint-averaging protocol: fixed AdamW, original
unit normalized MAE, 64 finite epochs, one thread, float64. Checkpoint selection
uses only the model's own inner fold; fixed blind refit ignores selection.

Direct dual predictions read only 22 official fields, even if the parent slots
contain NaN. Both Iron and Time are learned from FIT labels. No separate direct
Time-only model with a hidden inherited Iron prediction is claimed. Time
residuals use row-excluded FIT T2 predictions, same-FIT query parents, and keep
Iron exactly unchanged. Parent values are an output offset, never a routing
coordinate. Zero residual leaves reproduce T2 exactly; routing gradients are
initially zero and actual route motion after leaf updates must be inspected.

All fixed recipes share one recorded seed and objective. There is no radius,
width, tree-count, seed or epoch parameter grid. Actual matched T2/honest forest
controls remain required. Folds are repeatedly used development data, not a new
independent confirmation. The original 689 and official scores are excluded
from search reward. Local Bayesian structure ordering is finite grammar research,
not full Dream-RSI/RRSI or arbitrary source self-modification. A measured gain
over a weak table control alone does not authorize promotion over stronger T2.

Initial paired fixed/learned tables and actual T2/forest parents are protected. Only own-inner actual feedback selects the next unobserved hierarchical direct/residual branch. Finite exhaustion, related replay worlds, and uncalibrated noise floor are disclosed. All artifacts and actual forest controls pass the pre-metric gate before outer truth.
