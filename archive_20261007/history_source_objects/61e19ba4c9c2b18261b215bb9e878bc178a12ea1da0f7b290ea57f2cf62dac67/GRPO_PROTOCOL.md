# GRPO architecture-search protocol (root-gated proposal)

This branch is a proposal and source implementation only. A separate root gate
must approve the exact train capsule, fold scope, source hashes and label
boundary before `grpo_search` can be called.

The generator has five finite decisions: shared versus split main path, one
shared pair when the shared path is selected, one iron pair and one time pair.
All pairs are unordered combinations of the 21 official continuous fields
(210 choices). A shared graph therefore contains one common cross-feature edge
plus one target edge for each target. A split graph contains one target edge
for each target. The pair operator is fixed at 2→20→20→1 ReLU, and every
predictor uses the same positive log link and fixed Adam recipe. Structural
choices are the only search variables.

For a legal architecture search, create disjoint feature-only FIT-A and FIT-B
capsules within the chosen outer-training population. Each sampled graph is
trained from scratch on FIT-A. Its sealed predictions on FIT-B produce a reward
`-(WMAPE_iron + WMAPE_time)`. A group of at least two sampled graphs is
normalized by its own mean and standard deviation, then one clipped GRPO-style
categorical-logit update is applied. FIT-B is architecture-search data and must
not be described as an independent generalization estimate. Query/outer rows
and labels stay physically absent from both capsules.

The first bounded comparison should use a fixed group and update budget, then
fresh-train the selected graph against matched fixed shared, fixed split and
random graph controls. Controls use the same graph edge budget, operator,
width, optimizer, batch stream and from-scratch initialization policy. No
seed, learning-rate, width, operator, or checkpoint sweep is allowed.

The source archive already contains an audited finite pair supernet and fresh
hard graph factory. It is copied under `vendor/` for contract reference only;
no historical checkpoint, prediction or hidden label is loaded by this branch.
