# V16 official reproducibility snapshot

**Official score: 96.4618**  
Iron WMAPE: `0.035393`  
Time WMAPE: `0.035371`  
Split: `synthetic_round2_v2`, 322 samples.

This directory is the canonical source-level reproduction snapshot for V16. It is designed so another AI or the organizer can clone this repository and reproduce V16 from the official V2 data without needing any chat history.

## Reproduce from the repository

From this directory:

```bash
pip install -r requirements.txt
python train.py \
  --data-dir ../../round2_v2_20260922_96.2534/data \
  --model-dir models_retrained
python predict.py \
  --data-dir ../../round2_v2_20260922_96.2534/data \
  --model-dir models_retrained \
  --output reproduced_result.csv
python verify.py \
  --generated reproduced_result.csv \
  --reference reference_result_v16.csv
```

`train.py` imports the already frozen V10 ancestry implementation from `../parallel_rsi_v10_20260923/code/` and then trains the V15/V16 layers defined in `v16_model.py`.

## Exact V15 reconstruction fix

The historical reproduction mismatch for V15 was caused by an archival transcription error: the IMQ basis centers used by the submitted V15 span **4%–96% quantiles**, not 5%–95%. With the 4%–96% center contract, V15 is reconstructed from the official training data to about `1e-10` maximum numerical difference versus the exact submitted prediction file.

## V16 structure

V16 keeps the exact V15/V10 ancestry, then trains a pressure-decomposed Time P-spline with:

- 17 spline knots/centers;
- main roughness alpha = 10;
- interaction roughness alpha = 1;
- features including total, upper and lower pressure difference plus `coke_rate`;
- interactions `coal_rate × all_quality`, `lower_press_diff × coke_rate`, and `upper_press_diff × coke_rate`;
- Time blend = 35%;
- fixed cross-target propagation to Iron with exponent `c=1.5` and propagation blend `0.5`.

## Audit result

A fresh-directory cold-start was executed before freezing this snapshot: all models were deleted, the pipeline was retrained from the official four CSV files, saved, reloaded, and used for prediction. The resulting V16 predictions differed from the exact submitted V16 reference by:

- max absolute difference: `1.000444171950221e-10`
- mean absolute difference: `2.1584743654270625e-11`

Exact V16 result SHA-256:

`d58c73ff0979067b80ab97d028776b1860c22d663efd078e6f0f1dfa58005bbd`

Exact V16 submission ZIP SHA-256:

`97f28dafef6590a55ba8466ed869187e053c651cc0e63329980ef808466c3219`

## Direct-load model package

A full standalone code+trained-model package was generated and cold-start audited:

`AIC_V16_pressure_cross_target_code_model.zip`

Package SHA-256:

`410ffb912e5d70312303bfc67875114c875de296d6399ec9febd7d2bd1eb0660`

The repository is the cold-start reproducible source of truth. The standalone package additionally contains the fitted `pipeline.joblib` for direct model loading.

Do not overwrite this directory. A later model must use a new version directory and may replace V16 as `CURRENT_BEST` only after receiving a higher official score.
