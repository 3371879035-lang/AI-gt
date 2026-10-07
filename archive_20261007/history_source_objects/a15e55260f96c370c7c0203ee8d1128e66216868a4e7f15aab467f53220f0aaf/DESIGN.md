# Frozen typed-expert check

Each fold's winner, graph, epoch, mix and seed come from that fold's own completed
inner measurement. Also refit the already declared bias/PC expert-gate hypothesis
and the actual previous paired-mean and multi-fit controls. There are 12 jobs with
duplicate winner/coherent recipes in two folds, not 12 independent architectures.
No cross-fold mean or outer score chooses a graph, epoch or mix.

Use only the audited row-excluding outer teacher views from verification_v1.
Strict worker input fields have no query targets; the expert optimizer has no
selection callback. Match the T2, previous Product-PC, old multi-fit and previous
paired-mean reference predictions on exactly the same query identities. Historical
checkpoint ablations are diagnostics, not candidate models.

These are reused development outer folds. Original confirmation remains outside
search. No official score is reward or calibration; no external weights/data,
paid API, GPU rental or competition auto-upload is introduced.
