# FIT rank geometry inside joint soft posterior trees

This experiment borrows SBART section 2.3's rank coordinate idea, using only official FIT features and locally trained weights. NODE in this repository already used FIT quantiles; preprocessing is not new. The test changes soft path probabilities inside the actual joint-leaf and support-corrected field posterior sampler.

For each field, unique FIT knots receive average tied ranks, rescaled from the smallest to the largest average rank to [0,1]. Constants map to 0.5. Linear interpolation between frozen FIT knots maps midpoints to corresponding coordinate midpoints; thus supported hard FIT cells are preserved. Query tails clamp to FIT endpoint coordinates. No query features or labels estimate the map. The map is a private deployment dependency.

Fixed tau=0.1, 50 trees, 64 burn sweeps, 64 retained draws thinned by 2, depth 4, minimum leaf 16, 16 candidate cuts. Shared-field learning starts after the same actual rank uniform-field burn. Raw and rank coordinate chains do not share an actual burn state; only budgets and random seed are paired. The joint correlated leaf posterior and support-normalizer MH correction are unchanged.

Protect actual raw V22 uniform/shared Time and uniform direct controls, actual T2 and historical forests. Rank uniform Time/direct are exposed first; a finite local Bayesian policy absorbs own-fold inner feedback to order rank shared Time/direct/last. Graph, decoder and complete checkpoint 0 or 1 freeze before label-blind outer refits. Development folds have been reused; original 689 confirmation remains sealed. This is neither the authors' complete SBART nor arbitrary source self-research. Finite chains do not establish convergence or an irreducible noise floor.

Residual Time uses the lawful row-excluded FIT T2 offset; old Iron is exact. Independent direct uses only official 22 feature columns and ignores parent slots. External pretrained weights, external data, online inference and official score rewards are absent. No automatic competition upload.
