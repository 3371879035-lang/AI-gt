# V18D official reproducibility snapshot

Official current best:
- score **96.4723**
- Iron WMAPE `0.035183`
- Time WMAPE `0.035371`
- split `synthetic_round2_v2`
- 322 samples

## Reproduce

```bash
pip install -r requirements.txt
python train.py --data-dir ../../round2_v2_20260922_96.2534/data --model-dir models_retrained
python predict.py --data-dir ../../round2_v2_20260922_96.2534/data --model-dir models_retrained --output reproduced_result.csv
python verify.py --generated reproduced_result.csv --reference result.csv
```

Local clean cold-start result:
- exact byte-identical `result.csv`
- max numeric difference 0.0
- result SHA-256 `bb2568caf1a960b38cb90aa82d39d5ed4118833d3a5b27918cdc65e04d926448`
- pipeline SHA-256 `b2f999a734789765983666acbff4238012a3c11f3204936984b031f31e4d56c9`

The exact submitted `submission.zip` and `result.csv` are stored in this directory by hash. GitHub Actions independently re-runs train → predict → verify.
