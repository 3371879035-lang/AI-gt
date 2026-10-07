# Strict CJ-OM run gate

`freeze_cj_om.py` writes the immutable K=4 block and recipe freeze from the
existing E235 manifests. It does not train. The admitted runner must consume
only `FREEZE.json`, the hashed `distribution.py`, and the official training
`dataset.npz`/protocol. It must train 156 members (3 outer folds × 4 held
blocks × 13 recipes), save model/optimizer/RNG state per job, and never fall
back to existing in-sample member predictions. If the first segment cannot
pass source/data/row-role gates or cannot finish before the 10:00 BJT cutoff,
stop with a no-go report and preserve the freeze.
