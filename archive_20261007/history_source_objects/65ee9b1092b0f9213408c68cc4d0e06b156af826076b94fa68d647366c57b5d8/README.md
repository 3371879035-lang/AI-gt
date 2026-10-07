# strict_program_trustgate_v1

This is a new structural branch after the physical-L1 WMAPE v1 branch produced negative dual-target local outer gains. It does not use external weights, external data, query labels, outer labels, online inference, RL, or GRPO.

The predictor is a parent-anchored trust-region model. It appends FIT-standardized parent log predictions to the learned feature DAG, predicts a bounded correction of 0.08 log units, and multiplies that correction by an independently learned per-target sigmoid gate. Both final layers are zero initialized; the gate bias is -4, so the initial model is effectively the frozen parent. Training combines the physical column-normalized L1 surrogate with a log-residual SmoothL1 term and small correction/gate penalties.

Every segment records all candidate observations and only exposes the selected observation to the replay controller. Complete checkpoints include model, gate model, optimizer, NumPy/Python/Torch/CUDA RNG, DAG statistics, source hashes, and step count. Local outer scoring is metric-only and remains outside the runner.

Admission must pass before launching. Use `D:\python\python.exe -X utf8 -B runner.py --capsule ...` for dry checks. A local run uses 10 workers x 2 Torch threads (20 effective CPU threads); this branch is CPU-only and must not start or restart the separate cloud GPU WMAPE process.
