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
python verify.py --generated reproduced_result.csv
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

A local full-data rebuild of the V17 add-on reproduced the exact submitted V17 predictions to about `5e-11` maximum absolute difference. A direct-load combined V16+V17 package reproduced the submission to about `1e-10`.

Portable verification uses the 8-decimal canonical result digest:

`221e665630b79a7d263c9c52a116a83b6a10daf18bf3309203bcc174db317c76`

Exact artifact anchors:
- submission ZIP SHA-256: `d3c79b5edb850adae3b90ada7c4f699008b081479462dfb25f887d1e36bdf864`
- result CSV SHA-256: `946000cbb96147aa4f14e02b5e02978ed8405ad9fd093d85ebd67ef8eeee6888`

The exact submitted ZIP is preserved in this directory as `submission.zip.b64`; run `restore_submission.py` to recover and hash-check it.
