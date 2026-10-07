# V14 reflection

V14 completed on the local CPU path using 10 workers x 2 Torch threads. The replay controller selected one recorded candidate per segment with a world-local state and revealed only that selected transition to the pairwise ranker. The run was fit-only remotely/local-inner; the outer rows were scored only after prediction retrieval by `score_v14_local.py`.

The local outer gains were negative in both iron and time on all three folds:

- dev0: -0.0003150194, -0.0008426519
- dev1: -0.0000754875, -0.0005877648
- dev2: -0.0001444234, -0.0002292541

The replay control mechanism therefore did not improve the selected representation. The result is a valid research-only negative and no ZIP was created. The failure does not prove all structural search is exhausted: V14 changed the reveal/control schedule while keeping the same bounded DAG grammar and parent correction head. A new representation or a state-bound replay history is required before another policy sweep.
