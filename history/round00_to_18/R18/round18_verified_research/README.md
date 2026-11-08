# Round18 reconstruction research checkpoint — NOT a confirmed upgrade

This is an executable research candidate derived from the VERIFIED Round16 base.
It does NOT recover the source/model of the strong-sharing Round17 that the user
reported at 96.5566 on the platform. See `research_report.md` and
`evidence/input_identity_audit.json` before interpreting comparison scores.

Decision: preserve Round17 as the verified platform incumbent. The candidate has
slightly higher reused development means, but is lower on the historical
confirmation five-fold partition. No Round18 platform score exists.

## Run

```bash
python -m pip install -r requirements.txt
python run_round18.py predict
python run_round18.py train --output-dir outputs/new_train
python run_round18.py validate --rebuild --seeds 20261031 42 20261101 170731 180731
python evaluate_saved18.py
```

The production CSV is `outputs/result.csv`. Inference uses `outputs/model18.joblib`.
Only load serialized Python models from sources you trust. All fit code is included.
Three independent full fits, including one in the trimmed package directory,
produced the same CSV SHA256:
`d8bcdb60c8bb68c84948e9bfb1eaa171cdbd8fede74ae0dd935b05837c90b95b`.

## Contents

- `validation_metrics.json`: measured metrics, lineage/selection limitations, decision.
- `validation/`: per-row final out-of-fold predictions, row indices, fit counts.
- `results/`: actual screening predictions and failures; configurations are NOT
  independent full-pipeline fit counts.
- `cache/inner16/`: nested calibration experiment's inner predictions (not outer models).
- `base16/`: necessary historical Python source/configs/public data/runtime arrays.
- `evidence/`: the incumbent CSV, previous reports/metrics, and artifact identity audit.
- `frozen18.json`: frozen configuration and source hashes, before confirmation.
- `reproduction_manifest.json`: full-fit and packaged-directory reproduction checks.

Large (~790 MB) outer model caches and duplicate copies of the same full model are
intentionally omitted. Rebuild screening caches with `cache18.py`; do not claim
that reading archived predictions is new training. Preserve unique branch names
and file hashes rather than identifying models by the round number alone.
