# Shared relation graph V34

Primary: https://arxiv.org/html/2211.16887v2 sections3.1/3.2/4.2.
https://github.com/jyansir/t2g-former
https://raw.githubusercontent.com/jyansir/t2g-former/master/bin/t2g_former.py
lines75-229/344-375. This is an independent small regression adaptation,
not authors' full implementation or benchmark reproduction. Official FIT only,
random initialization, no outside weights/data or synthetic foundation prior.

21 distinct numerical affine32D embeddings plus FIT-category token and CLS.
Two 32D blocks, 4heads, pre-LN, shared sample head/tail linear, learned diagonal
relation and value projection. Perhead global column head/tail10D normalized
cosine with scalar bias -> sigmoid -> hard threshold .5. Straight-through
sigmoid gradient, exact hard forward. Row is query/head, column is key/tail.
Diagonal and CLS-key column forbidden. Empty outgoing rows use deterministic
highest allowed cosine edge, no labels/query-group dependence. This explicit
adaptation avoids the author's all-masked-row uniform-softmax issue.
Adaptive sample edges are q^T diag(r) k / sqrt8, finite -10000 learned-mask
logits as author, strict structural forbidden logits -inf. Finite learned mask
is an approximation, closed-edge mass/max score recorded; not an unbounded
scores guarantee. Dedicated CLS readout across layers vs feature mean is paired.
Final all-query block is used rather than author's last CLS-query optimization.

Same tensor allocation/initialization/FIT supervision for six modes per origin:
unmasked_mean, unmasked_readout, initial frozen_graph, learned_fixed_relation,
learned_graph, learned_graph_pc. Disabled tensors are not equal active capacity.
Last output head zero ensures initial Time exactT2, not identical hidden states.
All share .01 numeric reconstruction; optional two numeric-only PC steps
.2/(1+decoder Frobenius squared), no category/label reconstruction.

120 wholeFIT AdamW .001 decay .0001 updates, original-unit normalized MAE, clip2,
fixed architecture and radius-free grammar. Direct raw22 dual ignores NaN parent
slots. Time only lawful row-excluded ownFIT OOF outputoffset/residual; old Iron
exact. IDs physically disjoint. Owninner completes/checkpoints0/20/40/80/120,
selects checkpoint, freezes before blind outer. No querytruth in optimizer.
Initial mean/readout/frozen origins protected; ownfold Bayesian actual feedback
orders six unseen learned branches, not parameter/seed sweeps.
Actual V33 Time, V28 direct, strongest actual T2/forest controls required exact
before independent metric truth. Devfold reuse/related worlds/noise-floor
uncalibrated; finite exhaustion not learned stop. Identical replay terminals
not promoted as policy gains. No claimed official96.53 or submission candidate.
