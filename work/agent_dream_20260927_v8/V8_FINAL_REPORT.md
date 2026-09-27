# V8 continuation report

This continuation used the approved feedback loop: the active researcher read
each completed batch, compared exact local parents and the complete local
baseline, and authored a changed mechanism before the next batch. It did not
use the official leaderboard score as a reward, competition test labels,
external data, external weights, RL, or automatic upload.

## Decision

Do not create a new submission ZIP from V8. Keep the already verified official
best `ProductAugmented_322` (the `CURRENT_BEST.json` SHA-256 remains
`afba00fdb674425b4b18d172dd9f0073b6b6ca1b6409f66acebbeb4b082cf883`).

## Results

The repaired R25b run fixed two executor defects without changing the strict
`1e-8` baseline gate. On 1,377 reused development rows:

| Candidate | Local score | Delta from exact local complete baseline |
|---|---:|---:|
| Complete local baseline | 96.286387 | 0 |
| Joint full-rank residual | 96.222822 | -0.063565 |
| Joint rank-one residual | 96.229611 | -0.056777 |
| Attention output midpoint constraint | 96.124838 | -0.161549 |

The R26 mechanism change separated two hypotheses. A fitting-only Product
teacher curvature prior scored `96.248731` (`-0.037656`). Routing-only
Jensen-Shannon consistency scored `96.261560` (`-0.024828`). Routing was above
its exact R24 parent on both folds, but only by `0.002419` and `0.008800`.

That small gain did not reproduce. With two predeclared matched seeds, routing
was below its same-seed parent on both folds for seed 260928 (`-0.008348`,
`+0.000730` by fold) and seed 260929 (`-0.008478`, `-0.009253`). The branch is
therefore stopped rather than promoted or tuned further.

## Evidence and limits

The R25 engineering failures, repaired R25b outcomes, R26 outcomes, and both
replication batches are preserved under `evidence/r25*`, `evidence/r26`, and
`evidence/r27*`. Each portable archive verifies file hashes, prediction shapes,
and aggregate WMAPE arithmetic; it intentionally contains no labels or raw
data, so it cannot independently recompute hidden-label correctness.

The two development folds are reused: their training sets overlap 688 rows,
and each contains all rows used as the other fold's validation set. Thus these
are development screening results, not untouched confirmation. Extra seeds
are matched repetitions, not independent data. Composite fit counts are
reported as exact or lower-bound/unknown according to each model's metadata.

All V8 tests passed (`140 passed`), and all five evidence archives passed their
portable verifier. No official score was changed and no competition upload was
performed.
