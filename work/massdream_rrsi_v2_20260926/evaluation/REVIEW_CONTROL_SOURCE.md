# Independent control source bridge review

The fixed-founder control reuses round-00 predictions; new round-robin controls execute under the v2.1 runner. The whole source trees differ and are not described as identical.

Verified read-only checks:
- `map_prediction`: **True**.
- `delta`: **True**.
- `baseline_task`: **True**.
- `fit_predict_call_AST_equal`: **True**.
- `numerical_source_byte_equal`: **True**.
- `current_source_files_match_frozen_hashes`: **True**.

- Numerical learner and champion modules compared: **9**.
- Archived full-source manifest SHA-256: `96260208392d320e2072aea76b315c300bf07cbc7b3be3a43446b95336eee261`.
- Current full-source manifest SHA-256: `fd76285292c3700b794e7def4781afc80b2f43707059711f283c6181feb8a126`.

The comparison used Python ASTs excluding line-position metadata for prediction mapping, score deltas, baseline fitting and the exact learner invocation. All numerical learner and champion module bytes also match. The runner differences concern source-versioning and provenance checks.

`controller_pilot_v21/FIXED_RESULTS.json` retains each original source-hash dictionary; `controller_pilot_v21/PROTOCOL.json` records the new execution source dictionary. The two complete manifests are therefore recoverable even though the summary does not repeat both dictionaries.

This review establishes equivalence of the compared numerical source paths, not deterministic floating-point identity across machines or evidence of recursive search superiority. The cached fixed predictions are separately verified against their original hashes, recipe, seed, data and row-fold membership.
