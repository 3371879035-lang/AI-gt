# E235-parent Dream reflection — 2026-10-05

## What was actually run

1. `e235_parent_dream_run_20261005_0220b` rebuilt fit-only inner parent capsules,
   sealed the outer baseline against the verified E235 yardstick, and let a
   categorical GRPO policy choose bounded two-target residual networks. The
   final parent comparison is exact (`e235_parent_maxdiff = 0` on all folds).
   Outer gains `(iron,time)` were:

   - dev0 `( +0.00000605, -0.00010097 )`
   - dev1 `( -0.00006618, -0.00002279 )`
   - dev2 `( -0.00021403, -0.00015238 )`

   The policy stopped after four inner segments without a dual improvement on
   every fold. No ZIP was authorized.

2. `e235_time_only_dream_run_20261005_0300` froze iron to E235 exactly and let
   the policy search a new bounded time representation. Outer gains were:

   - dev0 `( 0, -0.00016733 )`
   - dev1 `( 0, -0.00006289 )`
   - dev2 `( 0, -0.00001983 )`

   The time-only branch failed its gate on every fold. No ZIP was authorized.

Both runs used 10 worker processes with 2 Torch threads each (20 CPU threads),
official training data only, no external weights, no test labels, and no
official feedback in the policy loop. The workers never received outer labels.

## Reflection

The earlier four W07-relative Dream runs were mis-parented and therefore cannot
be used to reject E235. The two runs above correct that error. Together they
show that a small post-hoc bounded correction, even when model-selected and
even when iron is frozen, has no stable cross-fold time direction. The official
E235 gain therefore comes from the warm-expert/SAM training trajectory and its
full fit, not from a locally learnable residual on top of its saved output.

The next meaningful mechanism is a new **training-side** representation or
expert-generation process whose parent is fit-local E235-compatible. Repeating
residual kernels, blend weights, bounds, seeds, or epochs is not justified by
these curves. Any new line must first pass a source/provenance gate and keep the
same 20-thread contract; it must stop after four consecutive failed feedback
segments and produce no ZIP unless all three folds improve the declared score
gate.

## Read-only archive scan

I also compared 132 AI2 experiments with all three saved E235 yardstick folds.
Zero experiments had a positive time gain on all three folds, and zero had a
positive dual-target gain on all three. This is recorded in
`E235_ARTIFACT_SCAN_20261005.json`; it is an archive comparison only, not a
training reward or an official-score inference.
