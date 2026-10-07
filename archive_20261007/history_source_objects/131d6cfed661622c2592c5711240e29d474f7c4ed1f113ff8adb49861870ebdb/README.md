# Pair Graph 20-thread causal-depth frozen source

This directory is source-only. The script does nothing by default.

- Toy checks: `D:\python\python.exe -X utf8 -B pair_graph_20_causal_v1.py --checks`
- Scientific launch requires the explicit `--run` flag and is not performed by the static acceptance step.
- The frozen worker contract is 10 spawned workers x 2 torch/BLAS threads = 20 worker threads; main process cap is 1.
- The policy is a group-relative categorical on-policy graph update (not full GRPO). Each segment samples 10 distinct shared/split graphs over 210 official feature pairs, excludes graph keys already tried, and stops a fold after four failed segments.
- Workers receive fit labels only. Outer/query scoring is performed in the main process after the graph recipe is frozen.
- Each admitted worker writes model, optimizer, all RNG states, preprocessing stats, graph, fit/query row indices, prediction, fit curve, source/data hashes, process identity, resume-update evidence, and independent checkpoint inference evidence.
- No candidate ZIP is created by this source.
- Causal change: fit-only per-target positive amplitude uses trainable log_amp, softplus, clamp [0.002, 0.03], and a small amplitude regularizer instead of a fixed 0.006 multiplier.

