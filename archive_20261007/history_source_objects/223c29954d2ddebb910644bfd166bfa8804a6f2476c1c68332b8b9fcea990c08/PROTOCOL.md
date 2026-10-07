# Frozen finite paired pilot

One dev0 pair: random_search versus evolution.16 candidates/generation,24 generations,4 genes/candidate, each at most15 nodes and depth4. Grammar add/subtract/multiply/protected divide a/(1+abs(b)), tanh/log1p(abs). Raw standardized numeric fields clip8; internal expressions clip64; spout is fit-only one-hot/unknown. There is no dimensional-physical law claim.

Candidate readout includes intercept, every raw encoded field and4 fit-centered/scaled genes.12 IRLS solves, smooth residual epsilon0.01 in fit-MAD-normalized Time units, slope ridge1e-6, fixed recipe. Fitness is positive-clipped physical hard-Time MAE. Selection labels choose a generation only after training; same-prefix curves required. Random control retains champions but never uses them to generate offspring. Evolution uses three-way tournament and half crossover/half subtree mutation. No hyperparameter/seed scan.

Maximum4 worker fits,384 candidate fits each,1536 candidate fits and18432 IRLS solves total. Own-refit chosen0 builds prep but trains no candidate. Each selection has25 curve entries including exact parent0. The final full learned selection champion is separately persisted/cold-tested even if selected0, as is selected own-refit. No additional fits for cold checks.

Original pinned worker selection then own-fit rebuild; selective decoder only tr targets, outer NaN. No parent Time feature or query outcome in fit/topology; no external data/weights. Full lineage and winning AST/coefs live privately. Public COMPACT has aggregate counts and internal scalar diagnostics only. No outer scoring or formal freeze authorized.

Native1; initial freeRAM5.9GiB/runtime5GiB; total cap20, two arms subject actual CPU/RAM admission, otherwise batch. Exclusive START records bind process identity and source. Fixed paired failure stops recipe; do not extend generation/count/lr/seed to rescue it.
