# CTES/DPSR anchored-v2 reflection — 2026-10-05

Run `D:\AI+钢铁4\research\overnight_cpu_20261005\gpu_ctes_dream_v1_runs\runs\run_20261005_125921` completed as `ctes_gpu_anchor_dream_freeze_v2`; no ZIP and no official score.

Anchoring fixed the v1 scale failure: the candidate means stayed within roughly 0.2% of the parent, instead of the v1 dev1 heavy tails. It still did not improve either target.

- dev0: iron `-0.000962004`, time `-0.001522075`
- dev1: iron `-0.001331417`, time `-0.000625111`
- dev2: iron `-0.001906051`, time `-0.001610667`

All folds exhausted four policy segments with no dual-positive inner graph. The anchor is therefore a calibration repair, not a score breakthrough. The current evidence says the explored token grammars add no stable dual-target signal at this budget, or the 0.015 correction cap suppresses a useful direction; it cannot choose between them.

Decision: stop this exact anchor-v2 branch after the prescribed four failures. A future branch needs its own freeze and should either use a control-preserving low-capacity mixture/regularized head or test a different fit-only state. No candidate export is allowed.

**Provenance warning:** the run source SHA is `6503b336eac8d83c5ac2acddf2a436f8e5b5eb5056e7372a7518c9532e12a9fc`, while the current local script has a different SHA; retrieve the exact remote v2 source before claiming local reproducibility.

No official feedback, test labels, external weights/data, or query truth entered the run.
