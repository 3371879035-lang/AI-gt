# Dream-RSI replay policy v24

Completed v23 discoveries are loaded as a replay pool.  A train-only policy
network learns the mapping from a frozen structural grammar to observed
dual-target gain, then selects actions for a fresh fit/hold run.  The policy
and all RNG states are checkpointed; holdout labels are scored only after each
fresh prediction is sealed.  This is a bounded reproducible Dream-RSI-style
implementation, not arbitrary code generation or an official submission.
