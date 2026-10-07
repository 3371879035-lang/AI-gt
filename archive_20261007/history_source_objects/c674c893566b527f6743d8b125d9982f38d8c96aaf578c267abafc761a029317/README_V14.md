# Strict Program Dream V14

This directory is an isolated V14 copy. V13 source and runs are not modified.

The executor uses the same fit-only capsule contract as V12/V13. Remote workers receive `fit_tokens`, `fit_targets`, parent OOF predictions, query tokens and query parent predictions only; query/outer labels are absent. The feature generator remains a bounded DAG grammar. The new control layer is a world-isolated replay policy:

1. `POLICY_SELECTION_V14.json` evaluates recorded V12 inner histories with leave-one-world-out replay.
2. Each online segment evaluates the current recorded candidate group, chooses one action using the selected policy and prior selected transitions, and reveals only that selected transition to the learned rank controller.
3. Unknown actions or mismatched state paths remain unknown; no score is fabricated.
4. Every segment stores replay state hashes, selected action id, source bundle hash and all candidate ids.

This is a bounded Dream-RSI-inspired replay controller, not unrestricted code generation or a claim of full Dream-RSI implementation. `STATIC_AUDIT_V14.json` is the admission gate. No training has been launched by the static audit.

Local launch: `run_local_v14.cmd` (10 workers x 2 Torch threads = 20 CPU threads).
Cloud launch: `master_cloud.py` with `STRICT_WORKERS=8`, `STRICT_THREADS=2` (8 slots, 16 worker threads), preserving the cloud slot cap.

Candidate packaging remains prohibited until a separate local outer scorer shows positive iron and time gains on all three folds against the matched parent, with query labels absent from workers.
