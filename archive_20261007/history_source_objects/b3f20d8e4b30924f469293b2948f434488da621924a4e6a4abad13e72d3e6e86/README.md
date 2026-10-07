# V17 official reproducibility snapshot

Official V17:
- score: **96.4662**
- Iron WMAPE: `0.035305`
- Time WMAPE: `0.035371`
- split: `synthetic_round2_v2`
- samples: 322

## Cold-start reproduction

From this directory:

```bash
pip install -r requirements.txt
python train.py --data-dir ../../round2_v2_20260922_96.2534/data --model-dir models_retrained
python predict.py --data-dir ../../round2_v2_20260922_96.2534/data --model-dir models_retrained --output reproduced_result.csv
python restore_submission.py
python verify.py --generated reproduced_result.csv --reference reference_result_v17.csv
```

The V17 layer is deterministic given the training rows:
- 32 bootstrap joint-IMQ models
- 80% row sample size
- replacement sampling
- seed 891
- geometric aggregation (mean in log prediction space)
- latent c = 0.35
- blend = 0.5
- Time unchanged from V16.

## Reproduction evidence

Local full-data rebuild of the V17 add-on:
- max absolute difference vs exact submitted V17: about `4.99e-11`.

Standalone combined V16+V17 fitted model:
- max absolute difference: about `1.00e-10`.

GitHub Actions independent Ubuntu cold-start:
- workflow run: `36026469149`
- conclusion: **success**
- train → predict → exact ZIP restore → numeric verify → model artifact upload: all successful
- max absolute difference vs exact submitted V17: `1.000444171950221e-10`
- mean absolute difference: `2.1117992103127843e-11`
- generated model SHA-256 on that runner: `c51952cacb755b264f416a834f02559e8213d13d694a1016cd8188ca0ca92b51`
- artifact ID: `10819855552`
- artifact digest: `sha256:6e0247ac737e7dfd06154b813c0c03b5dbf0604b4bf3ca6839abaaebc3322063`

The verifier intentionally uses numeric comparison against the exact restored submission. A prior 8-decimal hash check was removed because values within ~1e-10 of a rounding boundary can legitimately produce a different text digest despite numerically identical predictions.

## Exact artifact anchors

- submission ZIP SHA-256: `d3c79b5edb850adae3b90ada7c4f699008b081479462dfb25f887d1e36bdf864`
- result CSV SHA-256: `946000cbb96147aa4f14e02b5e02978ed8405ad9fd093d85ebd67ef8eeee6888`

The exact submitted ZIP is preserved here as `submission.zip.b64`; `restore_submission.py` restores and verifies both ZIP and contained result CSV.
