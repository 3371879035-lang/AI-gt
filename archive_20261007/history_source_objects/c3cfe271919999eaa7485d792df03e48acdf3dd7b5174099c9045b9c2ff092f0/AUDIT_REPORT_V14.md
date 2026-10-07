# V14 replay audit

`strict_program_dream_v14` is an isolated copy of V13. V13 files and runs were not edited.

## Admission

- `STATIC_AUDIT_V14.json`: PASS.
- Three capsules contain only fit targets, parent OOF predictions, query inputs and fold indices; forbidden outer/query labels are absent.
- Local dry check is 10 workers x 2 Torch threads (20 effective threads). Cloud wrapper forcibly sets 8 workers x 2 threads.
- No training or ZIP packaging was started by the static audit.

## Replay boundary

`replay_v14.py` replays only recorded V12 inner candidate rows. Each world has its own state containing selected action ids, prior dual gains, structural cost, seen operation families and a state hash. A candidate absent from the recorded segment is unknown and receives no fabricated score. The selected transition is revealed only after policy choice.

The V12 source logs do not contain a replay state hash for the proposal context. V14 therefore records `history_context_binding=V12_SEGMENT_ONLY_NO_REPLAY_STATE_HASH` and `context_alternative_paths_unknown=true`; it only reorders recorded action sets and does not claim counterfactual successor validity.

Leave-one-world-out selection is complete and selects `rank_greedy` by a one-vote tie. The vote is unstable (cost-aware, rank-greedy, and dual-worst each win one holdout) and every replay policy has negative mean dual gains. This is a control baseline, not evidence of a breakthrough.

## Online V14 behavior

For each new segment the runner evaluates the current fit-only candidate group, selects one recorded candidate using the policy and previous replay state, reveals that selected row to the pairwise rank controller, saves before/after hashes and all source hashes, then uses the updated controller to propose the next group. Query labels remain absent. A local outer scorer must still be run after retrieval; no candidate ZIP is valid without positive iron and time gains on all three outer folds.
