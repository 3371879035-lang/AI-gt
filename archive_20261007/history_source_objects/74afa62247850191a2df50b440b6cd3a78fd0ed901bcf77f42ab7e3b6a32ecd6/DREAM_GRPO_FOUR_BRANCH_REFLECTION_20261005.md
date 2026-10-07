# Dream / GRPO four-branch reflection

This report records the four valid structural branches run after the earlier
mixed-output and protocol-invalid runs were excluded. Each production run used
official training data only, 10 worker processes x 2 PyTorch threads, and a
same-fold parent-relative dual-target gate. Outer labels were scored in the main
process after the recipe was frozen. No ZIP was emitted.

## Branches

1. `grpo_dream_closedloop_run_20261005_0142`: typed two-view structural model
   trained from scratch. The policy sampled 243 proposals over 12 segments and
   updated from group feedback. Outer candidate WMAPE was about 0.277--0.292 for
   iron and 0.151--0.168 for time, while the parent was about 0.035--0.038.
   This is a valid failure: a free predictor cannot replace the strong parent
   representation in this data regime.

2. `grpo_trust_region_run_20261005_0148`: zero-gated parent-relative residual
   with a fixed small correction bound. Every fold reached four failed segments.
   Outer gains were dev0 `[-0.000149,-0.000292]`, dev1
   `[-0.000640,-0.000827]`, dev2 `[-0.001302,-0.001014]`.
   This is a valid failure: a small bounded correction still moves both targets
   in the wrong direction on sealed folds.

3. `grpo_kernel_dream_run_20261005_0152`: typed local residual-state kernels
   with shared neighbourhoods and agreement gates. Outer gains were dev0
   `[+0.000073,-0.000158]`, dev1 `[+0.000024,+0.0000003]`, dev2
   `[-0.000079,-0.000064]`. This is a valid failure: local residual geometry
   does not transfer synchronously to iron and time.

4. `grpo_consensus_dream_run_20261005_0156`: bootstrap residual views with
   signed/tight dual-target consensus. Outer gains were dev0
   `[-0.000027,-0.000047]`, dev1 `[-0.000034,+0.000003]`, dev2
   `[-0.000170,-0.000118]`. This is a valid failure: requiring independent
   residual views to agree removes noise but leaves no stable positive signal.

## Reflection

The four failures are materially different. They rule out, for this frozen
W07 research parent and this training capsule, a free from-scratch replacement,
a bounded residual correction, a local residual neighbourhood, and a bootstrap
consensus residual. The common evidence is that the parent residual contains no
stable train-only direction that improves both targets across the three sealed
folds. More epochs, more seeds, or more GRPO samples would not test a new
hypothesis.

The model did perform the requested self-Dream loop: it sampled typed structures,
received measured dual-target feedback, changed the next sampling distribution,
and selected/deepened/branched or stopped based on the observed result. The
result was negative, but the process was real and reproducible. The earlier
scaffold with a constant GRPO ratio, the worker/outer-label violation, and the
mixed-output directory are excluded from the four-failure count.

## Stop decision

The four-failure rule is now triggered. Do not launch another blind structure
search under this parent. A meaningful next experiment requires a new
protocol-correct parent capsule or a newly verified source representation; it
does not require another hyperparameter sweep. No official score or valid new
submission candidate exists from these runs.
