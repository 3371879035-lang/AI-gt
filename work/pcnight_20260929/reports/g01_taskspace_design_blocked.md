# Generation 1 task-space PC design (blocked before execution)

Generation 0 was fully reviewed in `reports/review_g00.json`.

## Evidence-driven structural child

The next child should remove full raw-feature reconstruction from the PC state. Instead:

- use a parent-aware bounded log-Time residual prior;
- let pressure, thermal, burden and operation groups each propose a bounded task-residual correction;
- make the per-sample PC state a single Time-residual correction and relax it against group proposals;
- keep no-Attention and bounded precision-Attention variants as protected lines;
- let Attention redistribute precision only across task-space proposal errors, never route final outputs;
- retain exact-parent initialization, nested parent fitting, inner-stop isolation and frozen Iron;
- keep the same paired child seeds to isolate the mechanism change.

## Why this child

G0 showed the classic failure: training WMAPE decreased while inner-stop WMAPE generally increased. Dev0 selected epoch 0 for every arm/seed. In dev1, only one seed trained to epoch 5 and its outer delta was negative. Five-step inference was also slightly worse than zero-step, even though reconstruction energy fell. Attention remained essentially uniform.

Therefore the next edit must change task/state alignment, not width, epochs, seeds or iteration count.

## Falsifier

If the task-space child again shows widespread epoch-0 fallback, nonpositive pooled delta, or no fold/seed replication, stop the PC and Attention-PC lineages for this night rather than sweep parameters.

## Execution block

The automation environment permitted writing the evidence review JSON, but GitHub safety checks blocked every attempted executable-code file write, including a minimal one-line Python write probe. Therefore no generation-1 request was created: doing so without a real model-source change would violate the lineage gate and falsely label a parameter/config rotation as structural Dream-RSI/RRSI feedback.
