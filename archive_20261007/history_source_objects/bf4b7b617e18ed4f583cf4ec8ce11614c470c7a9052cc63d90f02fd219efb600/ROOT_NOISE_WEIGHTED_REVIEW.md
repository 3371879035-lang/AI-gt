# Noise-weighted E235 v1 — audited root review

- Status: `COMPLETED_AUDITED_STOP`
- Freeze: `D:\AI+钢铁3\research\cross_project_diagnosis_20261004\noise_weighted_e235_v1\FREEZE.json`
- Result: `D:\AI+钢铁3\research\cross_project_diagnosis_20261004\noise_weighted_e235_v1\remote_results\RESULT.json`
- Audit: `D:\AI+钢铁3\research\cross_project_diagnosis_20261004\noise_weighted_e235_v1\AUDIT.json`
- Root review: `D:\AI+钢铁3\research\cross_project_diagnosis_20261004\noise_weighted_e235_v1\ROOT_NOISE_WEIGHTED_REVIEW.json`

This was a reconstructed epoch-0 run from the saved E235 model artifacts. It is not historical optimizer continuation. It used strict W07 train OOF predictions for the fixed Huber weights, excluded query truth and the original 689 rows, and ran one fixed coupling update with an unweighted control. It did not run full-fit and did not produce a ZIP.

## Aggregate

| method | dev0 | dev1 | dev2 | mean | positive folds |
|---|---:|---:|---:|---:|---:|
| fixed Huber weighted | -0.0179700 | +0.0019949 | +0.0013042 | **-0.0048903** | 2/3 |
| unweighted control | -0.0060934 | +0.0018156 | +0.0023116 | **-0.0006554** | 2/3 |

Both fail the predeclared aggregate gate. Huber weighting is worse than the unweighted control by -0.0042349 mean score points. The dev0 degradation is the decisive failure.

## Saved-state audit

All 12 checkpoint hashes match the recorded hashes. Every state has model, optimizer, NumPy RNG, Python RNG, CPU Torch RNG, and CUDA RNG. All model and optimizer tensors are finite. Every checkpoint loads into the saved E235 network, optimizer state restores, and decoded predictions are finite with shape 16x2. Expert-body tensors are unchanged between step 0 and step 1; only four coupling tensors move. Source and strict parent-OOF hashes match. Audit gate is valid.

## Reflection and decision

The experiment shows that lawful OOF Huber weighting does not repair transfer. The unweighted control is also negative, so the cause is not just the weighting rule. The sharp dev0 drop with small dev1/dev2 positives points to fold-specific coupling/representation transfer failure or an update-scale mismatch. The result does not prove that E235 is globally optimal, because this is neither full E235 retraining nor a new representation, and it is not historical optimizer continuation.

Decision: `STOP_NOISE_WEIGHTED_E235`; no ZIP and no submission candidate. Preserve the source, result, checkpoints, and audit for GPU migration. Do not sweep Huber constants, seeds, learning rates, or epochs.

