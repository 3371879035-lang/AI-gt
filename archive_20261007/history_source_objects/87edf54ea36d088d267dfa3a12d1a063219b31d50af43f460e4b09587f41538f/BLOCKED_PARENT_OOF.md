# Parent T2 OOF snapshot blocked

Status: **BLOCKED**.

This directory freezes the available data, recipe, deployment arrays, fold protocol JSONs, and historical fold reference arrays. It does **not** contain the exact fold-local T2 parent OOF required for a valid comparison.

Missing:

- six T2 Time member predictions for every row in each fold-local validation partition;
- fold-local T2 parent Iron predictions/model artifact;
- provenance (selected epochs and exact training source) for a cold replay of the deployed parent.

The deployment package contains 322-row test arrays only. Historical `champion_development_reference.npz` files contain 689/688/688 validation rows for an older/reference chain and cannot be substituted as exact T2 OOF. Re-training with the recipe would create a newly reconstructed proxy, not the frozen deployment parent. No substitute is used, no candidate is trained, and no local delta is reported.

See `BLOCKED_PARENT_OOF.json` and `snapshot_manifest.json`.
