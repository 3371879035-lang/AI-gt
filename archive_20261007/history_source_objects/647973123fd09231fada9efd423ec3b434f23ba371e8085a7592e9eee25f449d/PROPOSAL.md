# Independent hard gradient tree origin V31

Primary authors: https://github.com/s-marton/GRANDE
https://arxiv.org/html/2309.17130v3 Sections2,3.1--3.3.
Inspected author core implementation305--364:
https://raw.githubusercontent.com/s-marton/GRANDE/master/GRANDE/GRANDE.py
Author core sha53f58a980b751aca88ef61615d9e4b1904525952afcbed2678396c877f998064.
This is an independent small regression adaptation, not the authors' complete
training system or a replication of their classification benchmarks.

32 full non-oblivious depth3 binary trees have individual selector logits and
candidate threshold vectors at every node,8 leaf responses each. Hardmax yields
an EXACT one-hot feature forward; scaled softsign then round yields EXACT hard
binary splits. We implement declared identity backward STE operators. Selector
softmax and split softsign derivatives propagate in backward. These are biased
surrogate gradients; they are not finite derivatives of a hard discontinuous
forward function. Dense path products equal scalar tree traversal, mass1.
Thresholds initialize to FIT-feature quantiles. Input is21 continuous fields
standardized by FIT means/stds and FIT category one-hot+unknown. No labels enter
initialization of routing, no query stats, no ID order or hypothetical time.

Four same-initial-tensor/same-budget mechanisms isolate fixed-routing uniform
weights, learned-routing uniform weights, learned-routing global tree weights,
and learned-routing active-leaf-conditioned tree weights. The latter softmax
across estimators, exactly as the proposed instance weighting mechanism. Disabled
parameters remain allocated but do not count as active capacity. Old NODE V15
uses shared-depth soft entmax gates; this hard/non-oblivious/surrogate-gradient
representation is different. Narrow four task-directory homology search found
no GRANDE/GradTree implementation; no entire-history novelty claim.

Raw22 directdual ignores BOTH parent slots, including NaNs. LegalOOF Time branch
only uses its own row-excluded FIT parent as output offset and target residual;
query uses its own same-FIT teacher. Small random initial leaf values allow
route gradients immediately; a frozen identical initial tree bank is subtracted
so initial Time remains exactly T2. It is our random local reference, not a full
deployment checkpoint; it never trains. Old Iron exact throughout.

All official FIT rows exposed once per120 full-batch updates, Adam lr.01,
original-unit MAE normalized by FIT target means, gradient clip2. Fixed tree
count/depth/lr are not a parameter grid. Own-inner selects completed0/20/40/80/120
before label-blind outer refit. Every outer input excludes query truth, and
PRE_METRIC_GATE checks source/data/output and exact actual historical T2/forest
and V28 controls BEFORE outer truth. Query IDs physically absent from FIT and
upstream teacher FIT. Original689 never a search reward; devfold reuse explicit.

Codex diagnoses mechanisms; a finite Bayesian surrogate absorbs real own-fold
inner feedback to order two protected active-leaf weighting origins after fixed,
uniform and global mechanisms. Replay only actual observed trees. Exhaustion
is not learned stopping; related histories and uncalibrated controller noise
floor remain limitations. No claim of complete Dream-RSI/RRSI self-research.
No external weights/data, network inference, synthetic priors, RL or test labels.
