# Reproduce Dream-RSI-lite V2 (official 96.3589)

Common official V2 data are frozen at `work/round2_v2_20260922_96.2534/data/`.

First restore the exact online submission and the immutable V1 reference used by the iron blend:

```bash
python restore_artifacts.py
```

Then retrain V2:

```bash
python train_predict.py \
  --data-dir ../round2_v2_20260922_96.2534/data \
  --v1-result v1_reference_result.csv \
  --output reproduced_result.csv
```

The archive-time rebuild matched the frozen online `result.csv` to a maximum absolute prediction difference of `4.990852175978944e-11`.

Hashes are recorded in `experiment_report.json`, `MODEL_MANIFEST.json`, and inside `restore_artifacts.py`.
