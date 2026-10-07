# Cold A/E geometry transfer diagnostic

This is a transfer ablation of the existing V36 A-only encoder/E-estimator primitive onto the canonical RNC embedding and literal FIT-label-value kernel. It is not a new algorithm or a complete DreamRSI/RRSI system.

Three logical fold chains each preserve two cold encoders, both AdamW states, both RNGs and one label-blind equal-size A/E ID partition. For odd FIT size, the final label-blind leftover row is explicitly excluded. Each encoder initializes units/statistics and learns geometry from its own role only; the other role's labels may appear only in the literal decoder. No encoder inherits an old RNC checkpoint that has seen the opposite labels.

Every completed point has a fixed mean of the two disjoint label-value swaps as its sole external own-inner reward. The fixed self swaps use the same actual two encoders at the same point and remain a diagnostic control. The algorithm never picks self versus disjoint using outer scores or mix searches. Comparisons to old full-FIT RNC retain support-size, statistic, label-count and two-model averaging differences.

Rungs are 0, 256, 1024, 2048, 4096, 8192 per encoder. The first 2048 is an observation window, not evidence of sufficient training. Both encoder counters equal the logical step; total new optimizer calls equal twice that step, with all six encoders bounded by 49152 calls. The previously measured 99-point history selects the conditional checkpoint rule only. Actual new disjoint latest-versus-previous and latest-versus-prior-best losses control subsequent continue/stop and empirical Bayesian priority. Related development rows and row bootstrap intervals do not establish independent training noise, a noise floor, or policy improvement.

The worker input is a physical five-key FIT/query packet without query targets. Four real same-fold controls pass source/model/prediction/ID gates before each independent own-inner metric process opens targets. Preparation verifies all twelve controls first. Single-thread workers run Hidden/BelowNormal under the common resource lock, CPU<=92%, free RAM>=3 GB, global maximum14 and local maximum3. The driver may stop only its recorded exact identities at Beijing11:00.

This directory is preparation only until final model, actual-FIT and synthetic protocol gates pass and root performs the independent freeze/launch. Existing frozen research and normal completed drivers are unchanged.
