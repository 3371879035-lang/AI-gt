# Expert-token cross-attention Dream v5

This directory is a source-only admission package.  It binds the fit-local
V20Y iron parent and the 13 E235 time experts, then builds nested OOF time
tokens before a cross-attention dual head is allowed to train.  The default
command is a static/provenance check; it does not train and does not open
outer-valid labels.

`expert_token_runner.py --check` verifies the immutable source hashes, the
13-member manifest and (when `--caps` is supplied) the exact outer masks.
`--build-oof` is the runnable remote operation.  It refits each recorded time
recipe on the complementary rows of a three-way partition and predicts only
the held rows.  It never loads the saved warm `weights.pt` files.  Therefore
the resulting expert tokens are legal nested OOF tokens rather than
deployment-model predictions.  The fold-local V20Y parent token must come
from a separately audited capsule (`pt`/`pv`); a missing or unverified parent
capsule is a hard admission failure.

The eventual head is identity-initialized and anchored in the fold-local iron
and time-parent logs.  Its bounded dual correction is not a post-hoc CSV
edit.  A runner must write a fresh freeze with source/data/mask hashes before
training the head.  No ZIP is made by this package.
