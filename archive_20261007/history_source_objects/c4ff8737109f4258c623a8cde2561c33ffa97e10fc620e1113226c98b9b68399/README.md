# Zero-gated trust-region parent residual / GRPO v1

This is a new line after the from-scratch Dream/GRPO failure. A frozen parent
prediction is corrected in two log coordinates only when two predeclared
physical views agree. The gate starts at (approximately) zero, is positive,
and is clipped to a fixed trust region of 0.025 in each coordinate. The model
cannot replace the parent with an unconstrained predictor.

The Dream policy samples typed gate/fusion choices, evaluates four candidates
on a train-only selection fold against its same-fold parent, and updates with
group-relative **dual-target parent gains**. Feedback changes temperature,
forbidden choices, and update budget for the next segment. After policy freeze,
three outer folds are scored with four independent seeds. No official score,
test label, historical test prediction, external data, or pretrained weight is
used. A pass remains research-only and never creates a ZIP automatically.

Production layout is 10 worker processes x 2 Torch intra-op threads = 20 CPU
threads. Use `--smoke` for a short implementation check.
