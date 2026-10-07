# One frozen pair

Arms zero_edges / learned_edges. Two layers raw-d→16→1.5 grid intervals, cubic bases8 per edge, uniform extended knots -2.2..2.2 at0.4 spacing, knot support covers[-1,1]. Numeric inputs tanh(fit-standardizedX/2), spout one-hot/unknown; hidden output tanh(firstlayer/sqrt(rawwidth)). Same seed gives identical first-base/last-layer weights and zero first-spline coefficients. Control freezes first-spline coefficients; treatment optimizes them. All remaining parameters train in both. No adaptive grid or parameter menu.

Full-batch Adam lr0.01, gradient clip5, float64, direct positive-clipped physical hard-Time L1 divided by ownfit MAD; no regularizer/auxiliary loss/teacher. Epoch0 exactparent, epoch1 initialized cold function, epochs2..121 updates1..120.121 is a fixed clock, not a suggested rescue limit. Query labels select the checkpoint after the fit update only; topology/prep/optimizer never use query population or labels. Iron copied from parent.

Maximum four original-worker fits, four learned model initializations,480 optimizer updates. Each selection saves122 complete curves. Ownfit rebuild uses selected epoch;0 initializes no learned net,1 initializes but updates0. Learned final121 selection model is independently cold-tested separately from selected ownrefit. No extra fits.

Read first-spline gradient norms, coefficient delta, contributionRMS, first-base/last-coef deltas, every fit/inner curve, raw pre-floor minima/floor counts, ownfit support/prep fingerprints and raw readout width. Compare same-clock mechanism effect and strongparent separately. No outer score/formal freeze until separately authorized.

Preimport freeRAM5.9GiB/runtime5GiB; each native1,total20core admission cap, at most two arms otherwise batch. Source helper and immutable inputs require exact root gate. No externaldata/weights/paidAPI/RL, no hiddenlabels or receipts in fit. Failure closes fixed recipe without extra epochs/grids/operators/seeds.
