# FIT channel normalization V26

Borrow per-channel FC-normalization-GLU from TabNet Figure4, train from scratch
on own official FIT. Shared linear/affine tensors remain exactly equal to V25
initialization, with distinct population buffers for initial and each masked
input stream. Biased population variance, eps1e-5, no EMA/ghostBN claim.
Private GLUs have their own population statistics. Processing-only retains
the actual rowwise attentive normalization; all also changes attentive logits
to FIT-channel normalization. Uniform/sparse processing, sparse all; Time
residual and independent raw22 direct. No failed reuse/width/epoch/seed grid.

Each optimization forward sees only FIT. At every checkpoint, with current
weights recalibrate using FIT features only and freeze buffers before eval.
Recalibration cannot change optimizer parameters. Queries never update
statistics, regardless of batch grouping or features. Exact frozen owninner
step refit cannot inspect selection. Width32/decision16/3steps,120epochs,
0/20/40/80/120 checkpoints, MAE+.001entropy,lr.002,decay1e-4 unchanged.

All actual V25 uniform/sparse Time/direct controls use identical source and
must reproduce full curves/events/ID/pred/step. All candidate linear/affine
initializations and parameter counts equal paired V25 parents; added buffers
are explicitly declared. Strong T2 and forest controls precede outer metric
truth. Different normalization preserves different coordinates; actual
performance and the reason for the previous failure remain unproved.
No externalweights/data, querytruth, original689, official score or RL.
Limited ownfold Bayesian scheduling orders actual finite branches, no claim
of complete paper implementation, arbitrary-source self-study, learned stop
or policy improvement. Development folds are reused; noise floor uncalibrated.
