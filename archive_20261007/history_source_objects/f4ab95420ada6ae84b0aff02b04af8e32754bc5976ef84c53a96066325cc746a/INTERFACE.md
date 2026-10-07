# C063 composed risk source interface

This directory is source and tiny synthetic checks only. It is not a head READY,
candidate freeze, cache READY, outer launch or scientific improvement record.
The root controller owns all actual-data isolation gates and scheduling. No
completed actual C063 control jobs are refitted by this source preparation.

`composed_risk_head.py` exposes:

```python
fit_predict(config, x, y, fit_parent, qx, qparent, names, seed,
            selection_y=None, selected_settings=None, callback=lambda: None,
            *, phase="inner_selection", fit_parent_provenance=None)
```

`x`, `qx` are aligned feature arrays; `y`, `fit_parent`, `qparent` are two-column
Iron/Time arrays. `fit_parent` may be `None` for coefficient-scaled risk if no FIT
composition diagnostic is desired. Strict composed risk always requires its
complete calibrated row-excluded FIT parent. The strict worker must pass arrays
with the exact dtype and row order recorded in its packet.

`config` retains the actual original warm source/checkpoint paths and SHA256
fields, `coupling="bilinear"`, `readout="direct"`, `max_epochs=120`, and
`member_coefficient=59/1120`. `seed=261001` and warm checkpoint seed 260975 are
fixed. New controls use `config["risk"]` equal to
`coefficient_scaled_single_expert_risk` or
`strict_OOF_W07_composed_output_risk`. The short aliases
`coefficient_scaled_single_expert` and `strict_W07_OOF_composed_output` are also
accepted. `actual_C063_single_expert_risk` defaults to the byte-exact original
function from the adjacent copied source. Its pinned SHA256 is
`4515dd7323713d52720a1b7261f9cf955dc4eea7e6a4a8f7ec93b83754f5ad0c`.

All controls use original array-split FIT batches, batch256, AdamW lr .001 and
weight decay .01, gradient clip2, 120 inner epochs and checkpoint interval10.
There is no graph, seed, width, coefficient, learning-rate or epoch-budget sweep.
Only `selection_y` from the own-inner query selects among epoch0 and original
checkpoints. The unchanged original prediction semantics retain epoch0 as the
query parent; at positive epochs they use the actual expert difference followed
by the original FIT-derived bounds.

For `phase="frozen_outer"`, `selected_settings` is required and `selection_y` is
rejected before reading a parent or creating an optimizer. For the new risks the
fixed settings contain:

```python
{"epochs": selected_epoch, "coupling": "bilinear", "readout": "direct",
 "risk": canonical_risk_id, "member_coefficient_exact": "59/1120"}
```

The root must independently freeze and verify these settings plus source hashes,
inner RESULT hash, parent packet hash and actual capsule/model roles before
launch. This module checks the settings but does not issue a freeze or launch.
`epochs` must be one of 0,10,...,120. Supplying query/outer labels in config is
also rejected.

Strict `fit_parent_provenance` is a private caller binding:

```python
{"metadata_path": ".../OOF_PARENT.json", "metadata_sha256": "...",
 "fit_ids": own_fit_capsule_ids, "fit_idx": own_fit_capsule_global_indices,
 "expected_sources": frozen_cache_session_sources}
```

`expected_sources` must come from the trusted worker's previously frozen cache
session contract, rather than being reconstructed from the supplied metadata or
READY. Metadata and READY sources must both equal this contract, so an internally
consistent packet from a different source origin is rejected.

The metadata must use schema `strict_calibrated_W07_OOF_v1`, have
`complete_calibrated_oof`, `calibration_teacher_excludes_heldout_rows` and
`row_coverage_once` all exactly true, and carry nonempty `sources`, `raw_roles`,
`nested_roles`. It binds `fit_rows`, `fit_ids_sha256`, `fit_indices_sha256`,
`fit_x_sha256`, `parent_path`/`parent_sha256`, and
`ready_path`/`ready_sha256`. Optional `parent_array_sha256` is verified as well.
The parent NPZ may contain exactly `fit_ids`, `fit_idx`, `parent`; labels or extra
fields are rejected. Its arrays must equal caller arrays in dtype, shape, order
and content. The cache READY must have `status="READY"`, matching `sources`,
`required_job_count=378`, `completed_job_count=378`,
`all_required_jobs_complete=true` and `blind_artifact_gate_passed=true`.
This initial source contract admits the explicitly inventoried inner cache v1;
outer OOF cache preparation remains a later root-controlled stage.

Array SHA256 is computed from
`dtype.str.encode() + json.dumps(list(shape),separators=(",",":")).encode()`
followed by contiguous array bytes. ID SHA256 is compact UTF-8 JSON of
`[str(v) for v in fit_ids]`, with `ensure_ascii=False`. The module exposes
`array_sha256`, `ids_sha256`, `file_sha256` and `validate_fit_parent` so the future
worker can share these exact conventions.

Strict risk is
`mean(abs(clip(P + (59/1120)*(exp(clamp(log_f0+change,-25,25))
-exp(clamp(log_f0,-25,25))), .25*min_FIT_Time, 4*max_FIT_Time)-FIT_Time))
/mean_FIT_Time`. The warm/reference expert remains in-sample own-FIT as in
actual C063. The composed parent alone is row-excluded. The parent tensor is a
constant with no optimizer gradients. Original and coefficient-scaled risks
retain original float32 expert targets. Strict composed risk retains float64
parent/targets while the original float32 expert-difference/coefficient product
is computed before adding the parent, matching deployment operation order.

Outputs retain `model`, `prediction`, `train_prediction`, `selected_settings`,
`selected_iterations`, `curves`. New branches also return `risk`,
`member_coefficient_exact`, `parent_binding`, `immutable_reference_sha256`,
`coupling_initialization_sha256` and `original_source_sha256`. The saved model
API is `model.save(path)` / `ComposedRiskHead.load(path)`. Iron is copied from the
query parent. Curves record the objective, physical expert MAE, FIT composition
MAE, final floor/ceiling/clip fractions, exp-log clamp fractions, pre-clip
gradient norms, clipping fraction and optimizer steps.

Run the tiny CPU check with the only authorized interpreter:

```powershell
D:\python\python.exe -X utf8 -B research\overnight_breakthrough_20261003\baseline_recovery\composed_risk_v1\head_source\synthetic_checks.py
```

It prepares 12 synthetic FIT and 5 synthetic query rows and an untrained warm
checkpoint, compares a 10-epoch tiny original trajectory, exercises the two new
controls and the 120-epoch tiny inner checkpoint schedule, and writes
`SYNTHETIC_CHECKS.json`. Synthetic packet READY declarations are confined to a
temporary directory and removed after tests. They are not actual cache gates.

## Finite continuation after cache READY

The source-only continuation is `after_cache.py --prepare-only`. It has no wait
loop and never launches a head. Before cache SESSION/READY exist it returns
`SOURCE_PREPARED_WAITING_CACHE_READY`, opens no FIT capsule, imports no model
module and creates no output directory. Root explicitly invokes it when the
cache is complete:

```powershell
D:\python\python.exe -X utf8 -B research\overnight_breakthrough_20261003\baseline_recovery\composed_risk_v1\head_source\after_cache.py --prepare-only
```

Optional `--cache-session <path>` and `--output-root <path>` override the default
cache `../SESSION.json` and `head_source/prepared` destination. The entry point
then verifies the immutable cache SESSION, READY, data-output gate, matched
SESSION/source snapshots, completed actual inner C063 RESULT/model/prediction/
curves, original job/context and own-FIT warm checkpoint/metadata. Strict OOF
`expected_sources` come from that previously frozen cache SESSION; the warm
source is copied byte-exact from the actual matched snapshot into a separate
head snapshot. Cache and warm/head source maps remain separate.

The preparation performs finite **actual-FIT engineering** checks only after
READY. Per fold there are four two-epoch optimizer calls: actual original source,
its manual source-equivalence replay, coefficient-scaled risk, strict composed
risk. Across three folds this is **12 calls: 6 new-risk calls plus 6 short
original-equivalence calls, 24 FIT epochs in total**. These are engineering
checks; the completed 120-epoch actual control jobs are referenced without
retraining. No epoch selection labels enter these finite optimizer checks, and
the engineering outputs do not qualify a scientific candidate.

Preparation writes separate optimizer/query/selection NPZ files, a head source
snapshot, ENGINEERING_GATE, HEAD_SESSION, HEAD_PREPARED, and exactly six new
inner job configurations (three folds times the two risks). All are hash bound.
Partial differing evidence is preserved and causes failure rather than being
silently rebuilt. It prepares zero outer jobs. Repeated successful preparation
validates the existing session and returns its six configs.

Only a later explicit root launch runs one real head:

```powershell
D:\python\python.exe -X utf8 -B <head snapshot>\head_worker.py --job <one frozen job JSON>
```

`head_worker.py` records its process identity in WORKER.json before reading any
data or constructing an optimizer, verifies source/cache/session/job/context/
warm/control hashes, accepts only the six new inner risks, runs their fixed
120-epoch own-inner selection, validates saved inference and Iron, and records
RESULT/model/prediction/CURVES hashes. It never starts another process, reads
outer/689/official truth, or schedules outer refits. Root owns resource admission,
actual invocation, comparison with the referenced strong control, and any later
candidate/outer freeze.
