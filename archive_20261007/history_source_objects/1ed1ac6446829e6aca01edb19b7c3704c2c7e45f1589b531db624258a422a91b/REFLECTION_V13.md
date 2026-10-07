# V13 reflection

V13 completed three fit-only/query-only worlds on the cloud and on the local 20-thread runner. The model generated bounded feature DAGs and heads, then used the replay-selected `rank_greedy` policy to reveal one selected transition per segment. The cloud never received query or outer labels.

The independent local scorer found no dual-positive fold. Remote gains were dev0 `[-0.0003150194, -0.0008426519]`, dev1 `[-0.0000754867, -0.0005877631]`, and dev2 `[-0.0001444223, -0.0002292533]`; local reruns match within numerical noise. This is a valid negative result, not a submission candidate.

The failure is informative: the bounded feature grammar can create new structures, but the replay controller was still effectively a static one-step ranker. It did not learn a world-specific policy from partial revealed state, and the policy was not re-evaluated after V13 transitions. The next branch is V14: per-world state, leave-one-world-out policy replay, one selected transition revealed at a time, explicit unknown-action rejection, and complete provenance hashes. It will retain the same all-three dual-positive gate and will not fabricate future outcomes.
