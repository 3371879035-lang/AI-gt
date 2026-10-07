This directory prepares an independent read-only audit. No script has been run against research results by creating this directory. It does not modify the frozen worker/controller/snapshot, stop/restart a process, optimize a model, rebuild training trajectories, open an own-inner/outer label NPZ, or wait for more results.

Root may make one STATE cut at the next short check:

```powershell
& 'D:\python\python.exe' -X utf8 -B 'D:\AI+钢铁\research\overnight_breakthrough_20261003\warm_support_risk_v1\independent_audit\capture.py' --run-dir 'D:\AI+钢铁\research\overnight_breakthrough_20261003\warm_support_risk_v1' --out 'D:\AI+钢铁\research\overnight_breakthrough_20261003\warm_support_risk_v1\independent_audit\cut_0900.json'
```

The manifest contains the exact completed feedback-point RESULT/metric/job/checkpoint/model/prediction/CURVES/STAGES/stored-normalized-loss list and their hashes. It retains the exact captured STATE bytes and event count. A later result is outside that cut; capture never follows the live state. Use a new cut filename for another audit. Existing cuts and receipts cannot be overwritten.

Then root may run the corresponding independent audit once:

```powershell
& 'D:\python\python.exe' -X utf8 -B 'D:\AI+钢铁\research\overnight_breakthrough_20261003\warm_support_risk_v1\independent_audit\audit.py' --manifest 'D:\AI+钢铁\research\overnight_breakthrough_20261003\warm_support_risk_v1\independent_audit\cut_0900.json' --out 'D:\AI+钢铁\research\overnight_breakthrough_20261003\warm_support_risk_v1\independent_audit\review_0900.json'
```

The audit saves its own native identity before audit work. It verifies frozen source bytes, lawful blind packet/roles, original selected RNC source and migration state, new trained tensor hashes, AdamW and NumPy/Torch state, base-plus-additional counters, adjacent checkpoint provenance, recorded event/curve prefix consistency and the four actual controls for each completed point. It binds independent metric receipts and stored normalized loss rows without opening metric target packets. Stored scores and conditional checkpoint intervals are checked only against these stored losses, not recomputed from labels.

The controller's actual feedback-model hashes, latest-versus-previous/prior-best intervals, dispatch priority and continuation decisions are replayed from the captured observations. Ordinary checkpoint or cap stops are replayed. Administrative wall-time stops are source-bound but their exact wall-clock crossing is not reconstructed when the original event lacks a timestamp. Unknown arm outcomes remain priors. The reused development-row intervals do not estimate independent training noise or a noise floor; cap/time stops are not training-sufficiency proof.

Saved model/checkpoint objects are loaded for tensor/state/provenance checks, with no optimizer method invoked. Fresh saved-forward inference is deliberately absent (`fresh_forward_points=[]`). A separately reviewed fixed small forward list would require an explicit bounded adapter; this script rejects nonempty lists rather than silently widening scope. It never treats a partial cut as completion of the finite phase.

These manifests and receipts are PRIVATE and contain artifact paths and per-point development metrics. Publication needs a separate aggregate allowlist; do not publish checkpoints, row losses, FIT packets, models, predictions or raw manifests.
