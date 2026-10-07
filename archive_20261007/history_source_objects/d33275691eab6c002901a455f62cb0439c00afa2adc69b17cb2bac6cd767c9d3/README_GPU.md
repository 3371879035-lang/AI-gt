# DREAM-NAS on GPU — run instructions (self-trained only, no pretrained weights)

## What it does
A closed-loop structure search: a **policy over architecture knobs** samples candidates ->
each candidate is trained from scratch and scored on the official dev folds against the
E235 yardstick (blend gain + absolute WMAE) -> **GRPO-style group-relative advantages**
update the policy. This is the "model dreams its own structures" loop, with the reward
anchored on the real incumbent column.

## Files
- `dream_nas.py`   : the harness (policy + trainer + reward + logging + export)
- `data/`          : train_features.csv, train_samples.csv, test_features.csv, test_samples.csv
- `data/yardstick.npz` : dev0/1/2 idx + truth + incumbent (E235) prediction columns
- `out/`           : logs (`dream_nas_log.json`) + exported predictions

## Run (GPU)
```bash
python dream_nas.py --scope iron  --iters 400 --batch 12 --device cuda --hrs 5  --search_folds dev0,dev1 --out out_iron
python dream_nas.py --scope time  --iters 400 --batch 12 --device cuda --hrs 5  --search_folds dev0,dev1 --out out_time
python dream_nas.py --scope both  --iters 400 --batch 12 --device cuda --hrs 5  --search_folds dev0,dev1 --out out_both
# smoke test (fast, CPU ok)
python dream_nas.py --scope iron --iters 3 --batch 4 --device cpu --epochs 40 --smoke --data data --out out_smoke
```
Export a winning config (trains on all 2754 rows, predicts the 322 test rows):
```bash
python dream_nas.py --export_cfg cfg_best.json --scope iron --device cuda --out out_iron --epochs 400
```

## Notes
- Anything with `--scope iron` targets tap_iron, `time` targets tap_time_len, `both` joint.
- Only self-trained models: no checkpoints, no external data. The reward uses train-set dev folds only.
- Env: python>=3.10, torch (CUDA), numpy. 4090D is more than enough.