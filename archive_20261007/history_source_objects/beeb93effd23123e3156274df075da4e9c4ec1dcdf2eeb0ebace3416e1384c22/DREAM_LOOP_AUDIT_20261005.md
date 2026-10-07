# Dream/GRPO loop independent audit — 2026-10-05

## Scope

Read-only audit of `grpo_architecture_v1`, `grpo_adapter_v1`, and `run_pair_grpo.py` under this directory. No training was launched, no official/test rows were read outside the already saved FIT capsules, and no ZIP was created.

## Result

The valid-looking adapter and pair runs did implement a finite categorical policy that sampled four actions, scored them on labelled training folds, normalized group rewards, and applied a clipped likelihood-ratio update before the next round. That is a bounded model-driven structure-search loop. It is not yet a protocol-valid Dream/GRPO result because of the worker/scorer boundary and state-replay gaps below.

## Blocking defects

1. **Outer truth is inside workers.** `grpo_parent_adapter_v1/grpo_parent_adapter.py::worker` receives `Yv` and computes `wmape(pred,Yv)`; `grpo_architecture_v1/run_pair_grpo.py::worker` receives `yb` and computes `wmape(q,yb)`. The architecture search also passes `yv` into `fit_eval`. The current protocol requires outer truth to be physically absent from teacher/worker/optimizer/inference and attached by a separate scorer after prediction sealing. These runs therefore cannot be admitted as clean nested GRPO evidence, even though the labels are official training labels rather than test labels.

2. **The source scaffold has a silent no-gradient ratio bug.** `grpo_architecture_v1/predictor.py::grpo_group_update` uses `exp(log_probs - log_probs.detach())`, which is identically one and has no policy-gradient signal. `grpo_architecture_v1/grpo_architecture_search.py` repeats the same expression and also references `os.environ` without importing `os`. Do not use either source path as evidence of a valid policy update. `grpo_parent_adapter_v1` and `run_pair_grpo.py` do save `old_lp` and use `exp(new-old)` correctly, but they still inherit defect 1.

3. **Thread budget is below the requested 20.** The adapter and pair runners use eight processes with two Torch threads each (16 worker threads, excluding the coordinator). The pool runner is the only path with `ThreadPoolExecutor(max_workers=20)`. A 20-thread run needs an explicit 10 processes × 2 Torch threads (or another measured allocation), with CPU/RAM gates and `OMP/MKL` limits recorded; merely setting `torch.set_num_threads(20)` inside each worker would oversubscribe.

4. **The adapter coupling action is semantically duplicated.** `train_action` always trains the latent target `[d1, d0-C*d1]` and always decodes with `pred0=Pv0*exp(dv+C*du)`, even when `coupling=0` is named `independent`; that action is not an independent decoder and its policy branch is not what the grammar says.

5. **GRPO contract/state is incomplete.** Groups have four samples but no distinct-action check; zero-variance groups still divide by epsilon and update rather than skip. Iteration files store rewards and policy probabilities but not policy/optimizer state, Python/NumPy/Torch/sampler RNG, source/data hashes, or exact old-policy state hash. Exact resume/replay is therefore not demonstrated.

## New closed-loop finding

The newly added `dream_self_grpo_v1` fixes the worker/scorer boundary and uses ten workers x two Torch threads, but its inner policy reward is `median(group_wmape) - candidate_wmape`; the computed `parent_inner` is not used for the reward or feedback decision. Thus a candidate can be much worse than the parent and still be marked `deepen` if it is best within a bad group. The smoke record demonstrates this: all four trial WMAPEs are around 0.29--0.99 while the W07 parent is around 0.037, yet the controller records positive `best_gain` and `deepen`. This is a decision-logic defect, not a scientific improvement. Use parent-relative dual gains as the hard decision gate and group-relative reward only as a secondary ranking signal.

## Non-blocking findings

- Parent-relative targets in `grpo_parent_adapter_v1` use `Ytr` and `Ptr` on the selection training rows; there is no evidence of test labels or official receipts entering reward.
- Selection is done on dev0 and dev1/dev2 are read after policy freeze. This is a local research proxy with selection bias, not a fresh nested outer proof.
- The saved pair and adapter results are strongly negative on the checked fold; they are valid negative signals about those implementations, not evidence that every possible structure is exhausted.

## Minimal repair before another run

0. Fix the coupling branch so independent and latent coordinates have distinct targets and decoders; add a unit test that their prediction equations differ.
2. Freeze a worker packet containing only `X_train`, `y_train`, `X_valid`, parent predictions, graph/source hashes, and row indices; worker returns sealed predictions and a prediction hash only. Keep `y_valid` in a separate scorer process/directory that runs after worker exit.
2. Add finite-action/distinct checks and skip updates when group standard deviation is below `1e-8`; log `zero_variance`, clip fraction, ratio quantiles, KL, and policy-state hash.
3. Save and restore policy, optimizer, Python/NumPy/Torch and sampler RNG on every round; verify the next group bitwise in a fresh process.
4. Run 10 workers × 2 Torch threads only after a read-only RAM/CPU gate; record aggregate active threads. Require three outer folds positive for both targets against a matched parent before any deployment packaging.

Until these repairs pass, label the prior outputs `research-only/invalid-for-admission`; do not create a submission package.
