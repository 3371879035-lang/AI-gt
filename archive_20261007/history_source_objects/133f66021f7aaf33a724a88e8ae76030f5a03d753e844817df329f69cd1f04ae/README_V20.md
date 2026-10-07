# Dream-RSI structural interaction v20

This is a new mechanism, separate from the v19 gated projection. It builds a
pairwise interaction bank from the 22 fit features, learns pair gates on a
disjoint fit-only B split, hardens the top `pair_top_k` pairs, discards every
supernet prediction weight, and trains a fresh dual-head residual MLP. The two
heads predict iron and time corrections jointly around the frozen parent
prediction, so a candidate is evaluated on both targets at every fold.

`controller.py` is a small replay policy. It records every returned fold reward,
updates rank weights from observed rewards, and includes the resulting state
hash in the next proposal. Failed or unknown actions receive no fabricated
score. This is an auditable bounded Dream-RSI-style loop, not a claim that the
model invents arbitrary code or that this is full Dream-RSI/RRSI.

## Contract

* The capsule loader accepts only `X_fit`, `y_fit`, `parent_fit_oof`, and fold
  indices. Query/test arrays may be present for deployment metadata but are not
  loaded; any target-like query/outer/test field is rejected.
* Normalization, architecture selection, and model fitting use only each fold's
  training portion. The holdout portion is scored only after training.
* WMAPE uses the true-y denominator. No official score, outer target, or 689
  row is loaded.
* The saved checkpoint contains model, optimizer, RNG, sampler split, pair
  list, selected topology, and statistics. A fresh-process restore check is a
  required gate.
* `STATIC_AUDIT_V20.json` is a static/contract gate and the smoke output is a
  local execution check. Results remain `RESEARCH_ONLY_NO_OUTER_SCORE`; no ZIP
  is submission-ready without a separate nested-OOF and dual-positive gate.

## Run

```powershell
D:\python\python.exe -X utf8 -B runner.py --cap ..\strict_projection_v18\caps\dev0.npz --out run_v20 --segments 4 --workers 8 --candidates-per-segment 3
```

On a CUDA host `structural_core.py` selects `cuda` for each worker. Do not
claim GPU use from source alone; verify `device` in each observation and with
`nvidia-smi` on the actual AutoDL instance.
