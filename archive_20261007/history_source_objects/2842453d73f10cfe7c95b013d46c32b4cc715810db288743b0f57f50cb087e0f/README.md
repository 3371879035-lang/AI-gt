# V16 official reproducibility snapshot

**Official score: 96.4618**  
Iron WMAPE: `0.035393`  
Time WMAPE: `0.035371`  
Split: `synthetic_round2_v2`, 322 samples.

This directory is the canonical source-level reproduction snapshot for V16. Another AI or the organizer can clone this repository and reproduce V16 from the official V2 data without any chat history.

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

python verify.py --generated reproduced_result.csv
```

The verifier uses a portable canonical 8-decimal prediction digest:

`721376575c4b1d2771317046614295f60df0afc6a0ad33b86fb6b32136056459`

The exact official submission itself is separately anchored by its full-precision CSV/ZIP SHA-256 values below.

`train.py` imports the already frozen V10 ancestry implementation from `work/parallel_rsi_v10_20260923/code/` and trains the V15/V16 layers in `v16_model.py`.

## Exact V15 reconstruction fix

The historical V15 reproduction mismatch was an archival transcription error: the submitted V15 IMQ basis uses centers spanning **4%–96% quantiles**, not 5%–95%. With 4%–96%, V15 reconstructs from official training data at about `1e-10` maximum numerical difference versus the exact submitted prediction.

## V16 structure

V16 keeps the exact V15/V10 ancestry, then adds a pressure-decomposed Time P-spline:

- centers = 17;
- main roughness alpha = 10;
- interaction roughness alpha = 1;
- explicit total / upper / lower pressure-difference representation;
- `coal_rate × all_quality`;
- `lower_press_diff × coke_rate`;
- `upper_press_diff × coke_rate`;
- Time blend = 35%;
- cross-target Iron propagation with exponent `c=1.5` and propagation blend `0.5`.

## Cold-start audit

A fresh-directory audit was actually executed before freezing this snapshot:

1. copied the project to a new directory;
2. deleted fitted models;
3. supplied only the official four V2 CSVs;
4. retrained V10 → V15 → V16;
5. saved and reloaded the fitted model;
6. generated 322 predictions;
7. compared them with the exact official V16 prediction.

Measured differences versus the exact official V16 prediction:

- max absolute difference: `1.000444171950221e-10`
- mean absolute difference: `2.1584743654270625e-11`

The generated output and exact submission produce the same canonical 8-decimal SHA-256 above.

## Exact official artifact anchors

V16 result.csv SHA-256:

`d58c73ff0979067b80ab97d028776b1860c22d663efd078e6f0f1dfa58005bbd`

V16 submission ZIP SHA-256:

`97f28dafef6590a55ba8466ed869187e053c651cc0e63329980ef808466c3219`

Parent V15 submission ZIP SHA-256:

`26242cc01710d56dcab972ad5371d8cce6a482f4e945220381213d2c036587e8`

## Direct-load model package

A standalone code + actual fitted-model package was also generated:

`AIC_V16_pressure_cross_target_code_model.zip`

SHA-256:

`410ffb912e5d70312303bfc67875114c875de296d6399ec9febd7d2bd1eb0660`

It contains the fitted `pipeline.joblib`, source, manifests, official reference artifacts and audit logs. The repository is the cold-start reproducible source of truth; the standalone package is the direct-load handoff.

## Environment

```text
Python 3.13.5
numpy 2.3.5
pandas 2.2.3
scipy 1.17.0
scikit-learn 1.8.0
catboost 1.2.8
joblib 1.5.3
```

Do not overwrite this directory. A later version must use a new directory and replaces V16 as `CURRENT_BEST` only after a higher official score.
