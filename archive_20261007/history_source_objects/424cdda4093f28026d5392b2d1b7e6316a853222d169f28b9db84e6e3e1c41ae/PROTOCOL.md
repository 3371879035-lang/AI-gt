# CTES/DPSR protocol

This directory is a source-only admission package. It is not a training result,
does not contain a candidate ZIP, and has no official score.

The model consumes fold-local E235 expert output tokens: the V20Y iron parent,
the 13 E235 time experts, and the E235 time aggregate. Every token must be
generated from official fit rows only. The full deployment `v20y.joblib` and
full-fit `e235_model.joblib` are forbidden during fold selection.

For each outer fold, build expert tokens through an exact nested OOF plan:

1. Split `outer_train` into disjoint held partitions.
2. For each held partition, fit each expert on the complementary rows only and
   predict the held rows. These predictions are the only tokens used to train
   the CTES head on `outer_train`.
3. Fit the experts on all `outer_train` rows and predict `outer_valid` only
   after the CTES graph and training recipe are frozen.
4. The outer-valid labels are opened only by the independent scorer after all
   workers have exited.

The structure grammar is finite: gated or one-head attention pooling, `d_model`
8 or 16, and FiLM-like or low-rank target query heads. Optimizer, seed, data,
and epoch budget are frozen per admission. The policy can choose to deepen a
dual-positive graph, branch after a failed graph, or stop a graph after two
consecutive failed complete segments. Four complete failed graphs change the
method family; they do not end the overall research window.

The worker contract is exactly 10 workers times 2 Torch/BLAS threads = 20 CPU
threads. Workers never receive outer-valid labels, query labels, official
scores, or test labels. Export is allowed only after all three outer folds are
positive on both iron and time and the matched-control variability check passes.

The admitted runner uses a three-segment frozen update cap. After each segment
the worker records the real loss and gradient norm and the finite policy writes
``deepen`` or ``stop`` into the checkpoint; that decision controls whether the
next segment is executed. This is the auditable Dream loop for this line: it
uses only fit labels and local diagnostics, with no official score, outer-valid
label, or test label in the policy. A static source check does not imply that
the runner has been admitted or that a candidate has been produced.
