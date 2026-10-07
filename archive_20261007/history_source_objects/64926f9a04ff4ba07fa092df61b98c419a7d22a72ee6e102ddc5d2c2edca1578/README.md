# GPU group benchmark v1

This is a reusable launcher for a frozen, strict capsule-only structure-training source. It is not a training run and is intentionally unlaunched until an independent source package provides `ADMISSION.json` with `status=ADMITTED_FOR_REAL_RUN`, `STATIC_AUDIT.json` with `status=PASS`, and a frozen worker module.

The launcher uses one persistent `ProcessPoolExecutor` with **8 workers**, each configured for **2 Torch/BLAS CPU threads**. It records:

- source and capsule SHA256 hashes;
- strict capsule preflight (fit targets allowed, query labels/outer labels forbidden);
- per-job start/end/throughput;
- repeated `nvidia-smi` GPU utilization and memory samples;
- actual worker count and thread settings.

The worker module must expose `run_task(task: dict) -> dict`. The task receives a capsule path and a frozen job specification. The worker must keep outer/query truth physically absent. No ZIP is produced by this benchmark.

Example after source freeze:

```bash
python -X utf8 -B orchestrator.py --manifest BENCHMARK_MANIFEST.json --run
```

Default invocation is preflight only. Do not use a manifest that points to a full `dataset.npz` or any file containing query/outer labels.
