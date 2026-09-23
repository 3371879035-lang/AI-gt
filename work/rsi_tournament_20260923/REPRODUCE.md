# Reproduce V7A / V7B

1. Restore the official V2 data snapshot from `work/round2_v2_20260922_96.2534/data/`.
2. Restore V3's exact `result.csv` by running `work/dreamrsi_round2_v3_20260923_candidate/restore_artifacts.py`.
3. Use the pinned environment: numpy 2.3.5, pandas 2.2.3, catboost 1.2.8.
4. Run:

```bash
python train_v7a_v7b.py \
  --data-dir ../round2_v2_20260922_96.2534/data \
  --v3-result ../dreamrsi_round2_v3_20260923_candidate/result.csv \
  --out-dir reproduced_v7
```

The archive-time rebuild regenerated both frozen result CSVs with `max_abs_diff = 0.0`.

V7A formula:
`Iron = 0.50 * V3_Iron + 0.50 * latent(c=0.35); Time = V3_Time`.

V7B formula:
`Iron = 0.50 * V3_Iron + 0.50 * mean(latent(c=0.25), latent(c=0.35), latent(c=0.45)); Time = V3_Time`.
