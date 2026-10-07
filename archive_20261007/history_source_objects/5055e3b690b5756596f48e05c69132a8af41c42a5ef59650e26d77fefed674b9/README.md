# CPU optimization experiments, 2026-09-19

Original data location: `D:/AI+钢铁/初赛数据集`. Original submitted files remain unchanged.

The experiments did NOT achieve 90 or 100. No new official submission was made. See `D:/AI+钢铁/本轮优化实验报告.md` and `summary.json`.

## Environment

The local `venv` uses Python 3.12.14 and shared read-only bundled NumPy/Pandas. Additional packages were installed only inside this project venv. Exact relevant versions are in `environment_versions.json`.

For a clean environment install NumPy 2.3.5, pandas 3.0.1, CatBoost 1.2.8, LightGBM 4.6.0, scikit-learn 1.8.0, SciPy 1.18.1, pytest 9.1.1; temporal experiments additionally use torch 2.14.0+cpu. No GPU is required. Paths in `run_experiments.py` and the real-data tests need adjustment on another machine.

## Reproduce

From this directory in PowerShell:

```powershell
$env:AIC_DATA_DIR='D:/AI+钢铁/初赛数据集'
& './venv/Scripts/python.exe' -m pytest -q
& './venv/Scripts/python.exe' run_experiments.py
& './venv/Scripts/python.exe' run_complementary.py
& './venv/Scripts/python.exe' run_temporal.py
& './venv/Scripts/python.exe' run_trend.py
& './venv/Scripts/python.exe' summarize.py
```

`run_experiments.py` defaults to all configured cases and five months, so it will fill additional missing folds beyond the original 92 completed evaluations. The exact original commands are recorded below. Completed JSON/NPZ pairs are reused; use a separate copy with empty `cache` and `experiments` directories for a fresh rebuild. Do not reuse feature caches after editing feature code or source data.

Original evaluations:

```powershell
& './venv/Scripts/python.exe' run_experiments.py --cases original_rate enhanced_direct enhanced_rate enhanced_rate_d6 enhanced_direct_rmse enhanced_rate_recent enhanced_lgb_mae enhanced_lgb_rmse --months 2024-09 2024-10 2024-11
& './venv/Scripts/python.exe' run_experiments.py --cases timing_rate timing_direct timing_rate_recent dynamics_rate compact_rate_recent compact_rate_d2 --months 2024-09 2024-10 2024-11
& './venv/Scripts/python.exe' run_experiments.py --cases original_rate dynamics_rate compact_rate_d2 timing_rate_recent --months 2024-07 2024-08
& './venv/Scripts/python.exe' run_experiments.py --cases proxy_rate proxy_direct proxy_rate_d2 --months 2024-07 2024-08 2024-09 2024-10 2024-11
```

The original saved models can be checked without training:

```powershell
Push-Location aic_furnace_solution
& '../venv/Scripts/python.exe' pipeline.py predict --data 'D:/AI+钢铁/初赛数据集' --model-dir output/models --out ../baseline_reproduction
Pop-Location
```

`experiments/*.npz` stores IDs, predictions, true training labels and row indices, allowing metrics to be recomputed. `summarize.py` checks scores against each JSON, makes tables, computes exploratory blends and daily-block uncertainty. Predictions and true labels are official confidential competition data and are only for the user's local competition work.

`run_clock_probe.py` is explicitly a CONDITIONAL diagnostic and does not produce an eligible submission. `oracle_diagnostic.json` and `unavailable_information_diagnostic.json` contain nondeployable diagnostics, never test predictions or candidates. They must not be quoted as achieved scores.

`ridge_rate` failed badly in October due to unstable extrapolation; its zero score is retained. The early LightGBM import error in `experiment_run.log` was resolved by installing scikit-learn and restarting; `lightgbm_run.log` contains the completed six evaluations.
