# Fixed primary6000 and complete descriptive head curves

LOCAL ONLY. All18 RESULT/AUDIT identities and all60 saved point proofs/48 query arrays were checked before3 local own-inner target loads. No new training, inference, audit or SSH. No earlier point is selected for continuation.

| Arm | Head step | Mean saved FIT | Mean own-inner | FIT minus inner | f0 inner | f1 inner | f2 inner |
|---|---:|---:|---:|---:|---:|---:|---:|
| scratch_mae | 0 | 82.251229 | 82.605691 | -0.354461 | 82.602512 | 82.854226 | 82.360334 |
| scratch_mae | 500 | 97.822104 | 94.106770 | 3.715334 | 94.054218 | 94.118301 | 94.147789 |
| scratch_mae | 2000 | 99.069787 | 93.893670 | 5.176117 | 94.024485 | 93.832280 | 93.824245 |
| scratch_mae | 6000 | 99.368507 | 93.992452 | 5.376054 | 94.173246 | 93.891733 | 93.912378 |
| random_frozen | 0 | 82.251229 | 82.605691 | -0.354461 | 82.602512 | 82.854226 | 82.360334 |
| random_frozen | 500 | 89.702864 | 89.386986 | 0.315878 | 89.617591 | 89.277352 | 89.266015 |
| random_frozen | 2000 | 89.731020 | 89.421040 | 0.309979 | 89.560107 | 89.305011 | 89.398003 |
| random_frozen | 6000 | 89.725770 | 89.386094 | 0.339676 | 89.652617 | 89.262507 | 89.243157 |
| identity_ssl_frozen | 0 | 82.251229 | 82.605691 | -0.354461 | 82.602512 | 82.854226 | 82.360334 |
| identity_ssl_frozen | 500 | 90.851833 | 90.798321 | 0.053512 | 91.374120 | 90.046969 | 90.973872 |
| identity_ssl_frozen | 2000 | 90.921539 | 90.916508 | 0.005031 | 91.418225 | 90.182714 | 91.148584 |
| identity_ssl_frozen | 6000 | 90.926498 | 90.873110 | 0.053388 | 91.452882 | 90.121123 | 91.045325 |
| marginal_ssl_frozen | 0 | 82.251229 | 82.605691 | -0.354461 | 82.602512 | 82.854226 | 82.360334 |
| marginal_ssl_frozen | 500 | 90.301434 | 90.330168 | -0.028734 | 90.476983 | 90.549731 | 89.963791 |
| marginal_ssl_frozen | 2000 | 90.754159 | 90.653207 | 0.100952 | 90.738266 | 90.940798 | 90.280557 |
| marginal_ssl_frozen | 6000 | 91.064053 | 90.737866 | 0.326186 | 90.878434 | 91.057693 | 90.277473 |

At6000: marginal minus T2 mean −5.699863; marginal minus identity −0.135243; marginal minus random +1.351773. The fixed continuation gate fails. Scratch has a large FIT-inner gap, whereas frozen arms have weak FIT and small gap. These are distinct limitations.

The random and scratch arms differ in trainable capacity and total updates from SSL arms; only marginal vs identity matches SSL/head budgets. Point scores are descriptive and reuse the development inner folds. No calibrated noise or independent confirmation is available.

Evidence: D:\AI+钢铁\research\gpu_next_structure_scout_20261003\feature_contrastive_v1\production_v1\decision_review_6000_v1\ALL60_EXTENDED_CURVE_REVIEW.json SHA256 e7f43a27cf4e3b87779f6e7b77a7bbc38075cfdb4fda75bef634ef25f1ecc8a2
