# Dream-RSI feedback v19 (strict fit-only)

This is an independently frozen, uploadable batch entry. Its scientific label is
`single_selection_oof`: the same fit-only fold observations both select actions
and estimate them, so it is **not nested OOF** and makes no official-score claim.

Each segment evaluates only actions that were actually run. All observed fold
rewards are appended to `controller_state.json`; the small pairwise ranker then
mutates the best observed proposals for the next segment. `action_id` includes
the pre-update controller hash, and each segment records that hash. Unknown
outcomes are never assigned a score. Corrected WMAPE uses `sum(abs(y))` from
the held-out fit fold as denominator for both the candidate and parent.

Deployment arrays in the capsule are not read by the feedback worker. Query and
outer targets are forbidden. Every candidate writes its checkpoint, optimizer,
RNG state, and an in-process restore comparison; `restore_check.py` verifies a
fresh interpreter can reload the controller state and reference the same hash.

Static audit (no training):

```powershell
D:\python\python.exe -X utf8 -B D:\AI+钢铁4\research\overnight_cpu_20261005\dream_rsi_feedback_v19\static_audit_v19.py
```

GPU invocation after admission (8 workers × 2 CPU threads; do not run until
the parent task explicitly authorizes launch):

```powershell
D:\python\python.exe -X utf8 -B runner.py --cap ..\strict_projection_v18\caps\dev0.npz --out runs\v19_dev0 --segments 8 --workers 8 --threads 2
```

Resume uses the existing `controller_state.json`; completed segment files and
candidate checkpoints are retained. Results are local research evidence only.
