# VERIFY_ALL - every number re-derived from raw artifacts

Measured on the fold protocol: SUB rows = 2065
T2loc = 0.5*MDV + 0.5*M6 -> MAE = 4.69779

- nb10 base (c8_36): fold MAE = 4.65184 (dMAE vs T2loc = -0.04595)
- trust64 base: fold MAE = 4.64925 (dMAE vs T2loc = -0.04854)

## The quoted candidate projections (formula shown)

projection = 96.5116 (T2 receipt) + 0.0450 x |local dMAE| (+0.001 if iron k=1.75 holds)

| candidate | local dMAE (from logs) | projected | source of local number |
|---|---:|---:|---|
| unc_s125_k175 | -0.14312 | 96.5180 | Z:/research/stack3_weights.npz run (unconstrained LAD, 187 models) +0.001 iron -> 96.5190 |
| unc_s100_k175 | -0.13793 | 96.5178 | same run |
| stack3_s125_k175 | -0.11316 | 96.5167 | constrained simplex, 187 models |
| stack2_s125_k175 | -0.11276 | 96.5167 | constrained simplex, 171 models |
| bl18_w50_k175 | -0.07491 | 96.5150 | V18E 50%% + trust48 50%% |
| nb10_s100_champ | -0.05819 | 96.5142 | 36 c8 seeds base |

CORRECTION: an earlier message quoted unc ~96.5199; the correct value including iron is ~96.5190.
The 0.045 slope itself is an extrapolation from ONE positive receipt (W07b: local -0.0168 total -> official +0.0014).
There is no official verification of any of these projections; only submitting can test them.
