# One finite pair

Arms: zero_privilege versus observed_iron. Both use GradientBoostingRegressor absolute_error, depth3, leaf16, learning-rate0.05, subsample1, teacher80 stages, student80 stages, three shuffled fit folds and the fixed project seed. No parameter/seed search.

Original worker selection fit is rebuilt independently for own-fit refit. Teacher preprocessing and privileged Iron normalization use each teacher training fold only. Teacher held rows belong only to the current fit and may supply observed Iron, never held Time. Worker selection-query labels select the student prefix after the complete fit; they do not train the teacher or student. Outer labels must remain NaN. Student data are two weighted copies of its own fit-X, with official Time and fit-generated soft Time labels, each weight0.5. Student serving receives no Iron labels.

Maximum paired engineering allowance: four worker fits; twelve teacher native fits at80 stages and four student native fits at80 stages, sixteen native fits and1280 boost stages total. An own-refit with selected0 trains neither teacher nor student. Do not equate stage count with gradient epochs. Formal runs are not authorized.

Read every student stage curve and teacher fold traces. Separate teacher held-fit MAE, student hard/soft L1, relative mechanism effect and comparison against parent. Report selected0 truthfully. Preserve full learned selection model separately for same/fresh cold checks even when selected model is parent0; this requires no extra fit. Check student raw-X width, fit-only target hashes, no teacher Time overlap and own-fit rebuild. No outer score.

Each native worker uses one thread, preimport freeRAM5.9GiB and runtime reserve5GiB. Two arms can run only after root gating and actual admission within20 total busy cores; otherwise batch. No process interference. Fixed-pair failure closes this recipe; no automatic budget rescue.
