# Dream-RSI feedback v19 (strict fit-only)

The scientific label is `single_selection_oof`: fit-only fold observations
select actions and estimate them, so this is **not nested OOF** and makes no
official-score claim.

Each segment evaluates only actions that were actually run. All observed fold
rewards are retained in `controller_state.json`; the small pairwise ranker then
mutates observed elites for the next segment. `action_id` includes the
pre-update controller hash, and each segment records that hash. Unknown
outcomes are never assigned a score. Corrected WMAPE uses `sum(abs(y))` from
the held-out fit fold as denominator for both candidate and parent. Worker
failures remain `observed=false` rows and are excluded from ranking; they are
never converted into a zero reward.

Deployment arrays are not read by the feedback worker. Query and outer targets
are forbidden. Each candidate writes model, optimizer and RNG checkpoint data;
the runner invokes `restore_check.py` in a fresh process after each segment.

Static audit (does not train):

```powershell
D:\python\python.exe -X utf8 -B D:\AI+钢铁4\research\overnight_cpu_20261005\dream_rsi_feedback_v19\static_audit_v19.py
```

After explicit admission, GPU batch entry (8 workers x 2 CPU threads):

```powershell
D:\python\python.exe -X utf8 -B runner.py --cap ..\strict_projection_v18\caps\dev0.npz --out runs\v19_dev0 --segments 8 --workers 8 --threads 2
```

Resume uses `controller_state.json`; all segment files and checkpoints remain
in the output directory. This produces local research evidence only.
