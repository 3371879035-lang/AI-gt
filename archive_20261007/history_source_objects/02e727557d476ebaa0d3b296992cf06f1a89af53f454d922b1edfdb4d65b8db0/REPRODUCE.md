# Reproduce Dream-RSI-lite V3 time-surface candidate

Common official V2 data are frozen at `work/round2_v2_20260922_96.2534/data/`.

Restore the exact frozen V3 candidate submission:

```bash
python restore_artifacts.py
```

Restore V2's official result in the sibling V2 folder first (`python ../dreamrsi_round2_v2_20260922_96.3589/restore_artifacts.py`), then retrain V3:

```bash
python train_predict.py \
  --data-dir ../round2_v2_20260922_96.2534/data \
  --v2-result ../dreamrsi_round2_v2_20260922_96.3589/result.csv \
  --output reproduced_result.csv
```

V3 copies V2 iron exactly and regenerates only time. The archive-time rebuild matched the frozen candidate to a maximum absolute prediction difference of `4.999378688808065e-11`.
