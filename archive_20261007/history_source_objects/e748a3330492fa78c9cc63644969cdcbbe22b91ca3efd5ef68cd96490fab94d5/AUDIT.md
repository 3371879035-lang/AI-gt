# V7A cold-start reproducibility audit

Audit performed from a fresh directory using only the official synthetic_round2_v2 data files and the frozen V7A source code.

Commands:

```bash
python train.py --data-dir <official_data> --model-dir models_retrained
python predict.py --data-dir <official_data> --model-dir models_retrained --output reproduced_result.csv
python verify.py --generated reproduced_result.csv --reference reference_result_v7a.csv
```

Result:
- status: **PASS**
- max absolute prediction difference vs the exact official V7A result: `1.000444171950221e-10`
- mean absolute difference: `1.1180235481373055e-11`

A second cold-start test loaded the saved trained model files (no retraining) and produced the same reproduced result.

Reference V7A result SHA-256:
`2988521bafa051c3b5dc7251916da3f8b102d4d99d635b442f5fa84a1a0601b9`

Reproduced CSV SHA-256 differs only because of last-decimal floating formatting:
`e3096dcf89d3db3fcfd58159695c7df33f43087eaa080b137a66d7e8a180d5fd`

Pinned environment:
- numpy 2.3.5
- pandas 2.2.3
- scikit-learn 1.8.0
- catboost 1.2.8
- joblib 1.5.3

This audit removes the earlier dependency on a precomputed V3 prediction: the end-to-end training script reconstructs the V1 Iron branch, V2/V3 Iron, V3 Time, and V7A latent branch directly from the official V2 training data.
