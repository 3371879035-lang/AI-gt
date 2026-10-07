# C063 label-blind continuous training interface

The active production API has no query or selection target input:

```python
fit_train_unlabelled(config, x, y, fit_parent, qx, qparent, names, seed,
                     *, phase="inner_train", fixed_epochs=120,
                     checkpoint_callback=None, fit_parent_provenance=None,
                     resume_state=None, training_binding=None)
```

`x`/`y` are the current FIT features and Iron/Time targets. `qx` contains query
features and `qparent` contains the previously bound complete W07 prediction,
never query truth. `fit_parent` is the complete calibrated row-excluded FIT W07
parent. Query features/parents affect archived predictions only. The new API,
its closure and its return state contain no `selection_y`, `query_y`, `outer_y`
or `selected_settings`. It has no arbitrary `**kwargs` and rejects unknown
config fields so target arrays cannot be placed into an extra config entry.

For `phase="inner_train"`, only `coefficient_scaled_single_expert_risk` and
`strict_OOF_W07_composed_output_risk` are admitted, with exactly120 epochs.
`phase="engineering_two_epoch"` permits exactly2 epochs for finite engineering
checks, including original-risk update equality. The already completed actual
120-epoch original C063 control is referenced without retraining.

All branches retain actual C063 bilinear rank4/direct topology, own-FIT warm
member seed260975, coupling seed261001, coefficient `59/1120`, original
array-split FIT allocation with batch256, AdamW lr .001/weight decay .01 and
gradient clip2. A single optimizer and a single NumPy RNG run continuously.
Neither is recreated at a checkpoint; there is no seed, graph, width, rate,
coefficient or epoch-budget sweep.

The callback is invoked with `(model, query_prediction, curve_row, training_state)`
at epoch0 and each real checkpoint10,...,120. Engineering checks emit epoch0,1,2.
The callback may archive the model, prediction and curve row. Prediction and
curve are independent copies; the model is the current training object and
must be saved or deep-copied before later updates. The API rejects callback
changes to model weights, epoch, config, warm tensors or FIT normalization.
Checkpoint archives represent actual prefixes of one update stream.
Epoch0 keeps the actual parent's original baseline prediction semantics.
The callback receives a detached copy of the full training state. The kernel
restores the captured Torch CPU RNG in `finally`, including when a callback
intentionally interrupts after a committed checkpoint. Saving/replaying a
checkpoint cannot change the continuing optimizer's RNG state.

Strict resume accepts a saved `C063_unlabelled_training_state_v1` dictionary.
It contains `completed_epoch`, `optimizer_steps`, real `optimizer_state_dict`,
`coupling_weights` and its hash, local `numpy_rng_state`, `torch_cpu_rng_state`,
complete `curves` and `checkpoint_epochs` prefix, the caller's `training_binding`,
and an integrity hash. Its `binding` contains exact config/seed/names/phase/budget,
FIT x/y/parent and query input/parent array hashes, actual head/original/warm
source and checkpoint hashes, strict parent packet hashes, warm/FIT normalization,
reference/initializer hashes, NumPy RNG class and runtime versions. These are
hash/identity metadata; query targets are never included. Caller training_binding
admits Python hash/identity mappings only, rejecting target keys, arrays, tensors
and floats. The worker additionally binds committed file hashes before loading.

Resume reconstructs the immutable warm references and fixed initializer, verifies
every binding and complete prefix, validates coupling tensor names/shape/dtype,
AdamW parameter order/hyperparameters/full finite moments and step count, then
loads actual weights, moments, NumPy generator state and Torch CPU RNG. It
continues at `completed_epoch+1`, without re-emitting saved checkpoints. No
optimizer is reset from model weights. Epoch0 accepts the actual empty optimizer
state. At completed epoch120, it returns the full13-point result without another
callback or update. Engineering state is strictly bound to phase/budget and
cannot resume as production inner training. Returned `training_state` is the
complete final resumable state; the worker archives it as train_state.pt using
Torch's weights-only-compatible pure CPU Tensor/Python representation.

Curves contain only FIT objective/MAE, FIT composed output MAE, clip/clamp
fractions, pre-clip gradient norms, clipping fraction, optimizer step count,
reference/weight hashes and fixed-risk identifiers. The return value contains
the final epoch120 model/prediction, curves, checkpoint epochs, completed epochs,
optimizer steps, risk/coefficient and parent/initialization/reference/source
bindings. It does not select an epoch or compute a query metric. The root-owned
worker archives all13 checkpoints. A separate metric process must first verify
all jobs and checkpoint archives, then open the own-inner target packet and
select the checkpoint. The worker must never open that packet.

`config` accepts only `risk`, `coupling`, `readout`, `max_epochs`,
`member_coefficient`, `warm_checkpoint_path`, `warm_checkpoint_sha256`,
`warm_source_path`, `warm_source_sha256`, and the optional fixed optimizer fields
`batch_size`, `learning_rate`, `weight_decay`, `gradient_clip`,
`checkpoint_every`. Their required values are unchanged. Short risk aliases
`coefficient_scaled_single_expert` and `strict_W07_OOF_composed_output` are
accepted, and canonical identifiers appear in output records.

Strict parent provenance remains:

```python
{"metadata_path": ".../OOF_PARENT.json", "metadata_sha256": "...",
 "fit_ids": own_fit_capsule_ids, "fit_idx": own_fit_capsule_global_indices,
 "expected_sources": previously_frozen_cache_session_sources}
```

`expected_sources` must come from the trusted frozen cache SESSION, rather than
from the supplied metadata/READY. `strict_calibrated_W07_OOF_v1` metadata binds
complete calibrated OOF, raw/nested roles, exclusion/coverage, source and file
hashes. READY binds the same sources and all378 required jobs complete plus the
blind artifact gate. The parent NPZ contains exactly `fit_ids`, `fit_idx`,
`parent`, without targets. Its dtype, shape, order and values equal supplied
arrays. FIT x/ID/index hashes are checked. Scaled risk also checks this packet
whenever its caller supplies provenance; strict risk always requires it. Array
hashes use dtype.str, compact JSON shape and contiguous bytes; ID hashes use
compact UTF-8 JSON of string IDs.

Strict risk uses the exact original operation order:

```text
f_theta = exp(clamp(log_f0 + change, -25,25))
f0 = exp(clamp(log_f0, -25,25))
final = clip(P_OOF + (59/1120)*(f_theta-f0),
             .25*min_FIT_Time, 4*max_FIT_Time)
loss = mean(abs(final-FIT_Time))/mean_FIT_Time
```

The warm expert remains in-sample own-FIT as in actual C063. Only its output
parent is row-excluded. Parent tensors receive no optimizer gradients. Original
and scaled risks retain original float32 expert targets; composed risk retains
float64 parent/targets while the original float32 expert-difference/coefficient
product is computed before parent addition. The save/load API remains
`model.save(path)` / `ComposedRiskHead.load(path)`. Model state contains warm and
coupling weights, FIT units and fixed config; it contains no query truth or
selected settings. Iron is copied exactly from the query parent.

`fit_predict` remains **deprecated historical synthetic compatibility only**.
Its old query-label selection path must never be called by a real worker. The
prior attempt is preserved with hashes under
`pre_freeze_attempt_label_in_worker`. The old10 synthetic checks establish
mathematical/source equality; they never established actual worker physical
truth isolation.

Run the source's tiny synthetic check with:

```powershell
D:\python\python.exe -X utf8 -B research\overnight_breakthrough_20261003\baseline_recovery\composed_risk_v1\head_source\synthetic_checks.py
```

The check uses12 synthetic FIT and5 synthetic query rows with a prepared warm
checkpoint that was never trained. Added checks cover new API signature/AST/
closure isolation, original source two-epoch exact updates, all13 continuous
checkpoints, true optimizer prefix equality, checkpoint saved-model replay, and
query feature/parent perturbation leaving every optimizer checkpoint unchanged.
Additional minimal checks compare full2 epochs against interruption after1 plus
strict resume of1 epoch for original/scaled/strict risks. All checkpoint weights,
AdamW moments, NumPy/Torch CPU RNG, curves and predictions match bit for bit.
Epoch0 resume, completed-state no-update/no-reemit, weights-only state transport,
callback RNG isolation and changed source/config/FIT/weights/moments/packet/phase
rejection are checked. `strict_optimizer_RNG_resume_gate_passed=true` records
this real minimal synthetic check; it does not claim actual FIT or full120-run
resume validation. The previously passed14 synthetic gates are retained.
It writes SYNTHETIC_CHECKS.json with `actual_worker_physical_truth_isolation_proved=false`.
Actual worker file-access and physical capsule checks belong to the root-owned
worker/helper/metric protocol. No actual FIT preparation or optimization is
performed during this source-only revision, and no head READY, freeze,
scientific candidate or improvement is declared.
