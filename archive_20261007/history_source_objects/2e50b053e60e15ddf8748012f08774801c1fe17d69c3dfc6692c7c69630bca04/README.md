# Fixed build/regularity polynomial DAG

Source and synthetic contracts only. This is a small GMDH-inspired algorithm,
not full GMDH, DreamRSI, a benchmark result, or a submission candidate.

`gmdh_model.py` depends only on NumPy and Python standard library. It never
imports model_common, torch, a teacher, a cache or another research directory.
It exposes fit_predict and Model.predict/save/load. Save is plain JSON even
when a worker chooses a `.pt` filename. Predict requires matching positive
parent Nx2 to preserve Iron exactly; parent Time never enters fitting. Calling
predict without parent returns the direct Time vector for independent serving.

Recipe: retain 8 units per layer, at most 4 layers, normalized six-coefficient
quadratic units with mean squared target risk plus 1e-6 squared slope penalty,
unpenalized intercept. Build target mean/std, numeric mean/std, nominal spout
vocabulary and all unit input/design scales use build only. Nominal values are
onehot; unknown categories become all-zero indicators. No sequence is invented.

The approximately 70/30 split sorts SHA256 of canonical float64 raw X rows.
Whole duplicate groups stay together, so the exact fraction can deviate from
70/30. Signed zero is canonicalized for grouping. Within identical X groups,
label sorting canonicalizes floating arithmetic; it never changes split or
vocabulary. Insufficient distinct groups fail closed. No query row identities
or global dataset IDs enter the split. Synthetic row permutation is bitwise.

Regularity MAE selects units and stops expansion. Coefficients remain build-only.
The full algorithm rebuilds independently in each current fit, including refit;
there are no selected training epochs. Worker query labels only report the metric
of the already fixed model. Query X is first evaluated after topology selection.
The flat arm shares every first-layer candidate exactly, then forbids recursion.
The contrast is recursion plus declared adaptive regularity control; recursion
also adds candidate opportunities and effective degree/capacity. It does not
isolate composition alone or establish superiority to equal-capacity controls.

No candidates are silently discarded: nonfinite candidate design, coefficients,
predictions or regularity risk invalidate the build. Nonpositive intermediate
candidate values are allowed as polynomial latent coordinates. Final selected
Time must be finite and positive for every served row; there is no query clipping,
fallback or query-induced topology change. A final serving failure is invalid
engineering evidence, not a negative score or a zero control.

Ordinary build/regularity and train predictions are not honest OOF estimates.
Regularity labels adaptively train topology; they are not unbiased validation.
The 70% coefficient sample and this topology-learning boundary jointly change
the recipe. Ridge square loss differs from physical MAE, and repeated-field
recursive polynomial degree differs from CP distinct-field interaction order.

Nine synthetic contracts pass, including nonzero recursive fit, first-layer
identity, regularity coefficient separation, query-label invariance, nominal
vocabulary, row/duplicate handling, exact declared ridge stationarity, failclosed
serving and independent fresh-process JSON parity. TEST_REPORT records measured
duration and an initial fixture failure. RESOURCE_GATE records RAM/core limits.
The newly requested resource gate arrived after the first failed invocation;
subsequent runs gated before NumPy import. Verification reran the gate after
finite-state guard changes; no wait or real-model work occurred.

Run synthetic only with `python -B test_contracts.py`; the script sets numeric
thread environments to 1 before NumPy. Real worker integration is not authorized
by these files. Root must read source, tests and binding inventory first.
