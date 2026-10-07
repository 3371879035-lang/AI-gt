# V13 Matern32-joint — unscored candidate

Official best remains **V7A = 96.3936**. V13 has no official score yet.

## Frozen recipe
V13 keeps V10 Time unchanged and adds one fixed Iron diversity branch:
- union feature set UC (13 features);
- StandardScaler;
- 13 train-quantile centers per feature;
- Matern-3/2 basis, gamma = 0.35;
- multi-output Ridge alpha = 0.3 predicting [log(Iron), log(Time)];
- latent reconstruction c = 0.35 using V10 Time;
- final Iron = 50% V10 Iron + 50% Matern branch;
- final Time = V10 Time.

## Search / anti-overfit accounting
This branch came from a broad lineage screen, so search exposure is explicitly penalized instead of ignored.

Evidence after selection:
- historical screen: 5/5 positive;
- two historical critic partitions: 10/10 positive;
- six separately created fresh 80/20 holdouts: 6/6 positive;
- fresh 5-fold audit: 4/5 positive, worst gain -0.003372;
- across the 11 fresh splits: 10/11 positive, mean +0.010917, 95% LCB +0.007328;
- search exposure = 864; penalty = 0.006763; exposure-adjusted robust score = +0.000565.

These are local validation facts, not an official-score prediction.

CatBoost diversity, spline, PLS/shared-linear, nonlinear target transforms and several low-capacity meta-stacks were also explored/rejected in the surrounding search history. V13 is the surviving kernel-lineage representative.

## Exact artifacts
- submission ZIP SHA-256: 8d3548ad47327fabc0889d571b9dc23afcdf080bb112b2174d9c504d3e15c274
- result.csv SHA-256: 660db5e4b654d141ede407c6bc62ac8613c4a38c9b1e072e3c2841058b619a2c
- pipeline.joblib SHA-256: 37e2822dee54df67bf59511c9d519f04ee8198725910d9f7f2687ed16cdc770e
- code/model recovery ZIP SHA-256: c388125ae36e4bef74d263163a45d0f1edd4c1c50134d5c5502460a6fbc1bb19

The actual fitted 4.18 MB pipeline is not uploaded through the current connector; deterministic training code and its exact hash are preserved here.
