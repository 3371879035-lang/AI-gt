# OOF5 dual-target protocol audit

## Scope

This is a read-only audit of `run_oof5_dual.py` and its imported source. It does not train, alter the frozen runner, or treat the copied `dev0_RESULT.json` as a new run. Older project trees are read-only; this note is the only new artifact written here.

## What the code actually fits

For each outer development fold, `run_fold` obtains `tr` and `va` from the stored parent packet. The five inner folds split only `xt, yt = X[tr], y[tr]`. Each inner baseline and soft-tree fit receives only its inner training rows; the held-out inner rows are used only to collect `oof_base` and `oof_tree`. `alpha` is computed from `yt`, `oof_base`, and `oof_tree`, so the coefficient is an inner-OOF training-side quantity. The final baseline/tree refit receives all `xt, yt`, and the outer `yv` is used only after prediction to compute the reported metric.

That is the static data-flow result. It is not a physical isolation result: the same process loads full `dataset.npz` (including `y`) and writes `truth=yv` into `dev0_predictions.npz`. An independent worker must receive a feature/split packet without outer labels, and a separate scorer must attach labels only after the worker returns predictions.

The stored W07 parent packet itself contains only indices and predictions (`train_idx`, `valid_idx`, `selection_*`, `train_oof`, and `valid_pred`); it does not contain labels. This is suitable for a worker packet after removing the full dataset load. The worker should use the canonical training CSVs locally or receive only `X[train_idx]`, `y[train_idx]`, and `X[valid_idx]`; the latter is the simpler fail-closed contract.

## Exact dev0 interpretation

The copied dev0 result reports:

| comparison | iron WMAPE | time WMAPE |
|---|---:|---:|
| stored W07 parent | 0.03770011018077062 | 0.03741327173589422 |
| matched V20Y baseline | 0.03770011018077062 | 0.03718566220004127 |
| OOF5 mixture | 0.03767017198819384 | 0.03716900898716917 |

Against the stored W07 parent, the apparent gains are `+0.000029938192571` iron and `+0.000244262748725` time. Against the matched V20Y baseline, the OOF5 mixture contributes only `+0.000029938192571` iron and `+0.000016653212872` time. Thus `0.000227609535853` of the reported time gain versus W07 comes from the baseline-version difference, not OOF5. The tree itself is worse than the matched baseline on both targets (iron WMAPE 0.04598617876518045; time 0.048985625980454285); the fitted alphas are only 0.0281479891 and 0.0104250390.

The dev0 result is therefore a small matched dual improvement, not evidence for a large breakthrough. It is also only one outer fold. The copied result is marked as imported from the prior output root, so it cannot be called a fresh AI+钢铁4 run.

## Required repair before candidate status

1. Build a packet containing source hashes, feature names, `train_idx`, `valid_idx`, `X_train`, `X_valid`, and parent predictions; do not include `y_valid` or any full `y` object in the worker packet.
2. Run the worker in a separate process with an allow-list of input keys. It must emit predictions, recipe/seed, fitted-state digests, and no labels.
3. Run a separate local scorer that joins the returned predictions to labels by the frozen `valid_idx`, after worker exit. Keep scorer output outside the worker working directory.
4. Recompute dev0, dev1, and dev2 from the same canonical dataset and W07 packets. Require positive iron and time gain in every outer fold against the same matched parent recipe; report mean gains as a secondary statistic.
5. Freeze the final OOF recipe only after a pristine inner split or pre-registered selection rule. The historical 689 confirmation rows are not a selection source.
6. For a submission candidate, refit from the frozen recipe on the permitted training rows, run a fresh-process exact replay, verify all 322 IDs and output hashes, and retain the worker/scorer provenance. A dev0-only or W07-versus-V20Y difference is not enough.

## Current conclusion

The code's alpha fitting is training-side OOF, but the process boundary is not truth-safe and the only visible gain is small and one-fold. No candidate or official-score claim is authorized from this artifact.
