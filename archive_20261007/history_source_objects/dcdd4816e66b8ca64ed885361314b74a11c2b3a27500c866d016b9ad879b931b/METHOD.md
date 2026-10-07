# Crossfit supervised geometry, V2

The V1 branch interpolated FIT well (representative train approximately 99.8, selection approximately 94.2-94.8), while its full PSD metric was generally weaker than diagonal or fell back to the first fit. This version changes the metric supervision. It is not a ridge, seed, bandwidth, or depth sweep.

The original RFM class is copied without modification. `create({... , "crossfit": false})` remains the historical control. Tiny engineering tests compare its prediction arrays, metric and selected step against the old source exactly. Real historical controls must still be checked by the main runner before drawing model conclusions.

For `crossfit:true`, FIT is deterministically partitioned into three held groups. Each subteacher's support excludes its held group. Every subteacher independently owns its support preprocessing, target center/scale, affine mean, bandwidth and recursive geometry trajectory. Its support-only fitted function is differentiated at the held FIT features. These gradients are mapped by the chain rule to the full-FIT model's standardized feature and target coordinate system. Their average outer product defines the next full-FIT model metric. The full model then solves KRR on all its FIT labels using that geometry.

Importantly, a subteacher is not refitted using a global metric which already absorbed its held labels. Its later geometry iterations also see support only. Perturbing one held group's labels leaves its own subteacher coefficients and geometry unchanged; it can change the other subteachers and the final full-FIT model, which legitimately train on those rows. This is internal cross-fitting, not an outer generalization result or a guarantee against overfitting. No local query labels or features enter any geometry trajectory.

`metric_scope:per_target` gives Iron and Time separate PSD or diagonal metrics. Only that head's gradient forms its geometry, so conflicting two-task gradient directions are not forced into a single distance. Both use a single recursion step selected by combined inner WMAPE after their trajectories are complete. Optional `field_masks:[iron_indices,time_indices]` restrict both affine mean and kernel metric. Indices must be unique and valid. Masks supplied from older recipes must be described as historical priors, not discoveries from these new data. Default masks are all fields; this implementation does not silently import any legacy field list or select masks on query scores.

Configurations for the main runner:

- Historical control: `{mode:diagonal, kernel:laplace, iterations:5, crossfit:false}` with the exact old recipe.
- Shared crossfit metric: `{mode:full, kernel:laplace, iterations:5, crossfit:true, metric_scope:shared}`.
- Diagonal crossfit metric: same with `mode:diagonal`.
- Task-specific crossfit metric: `{mode:full, kernel:laplace, iterations:5, crossfit:true, metric_scope:per_target}`.
- Optional task-specific known-field restriction uses the same mechanism plus explicit historical masks, never an outer label-selected mask.

API stays `create(cfg).fit(x,y,selection=(sx,sy),fixed=None,seed=0)` with `steps/curves/parameters`. `fixed` integer or `{steps:n}` ignores selection completely. A maximum of five kernel fits is enforced. Predict returns positive `(n,2)` Iron/Time values. Curves record real metric changes, eigenvalues, interpolation gap and held gradient magnitude; per-target curves contain both head records. Pickle supports offline saved-model inference.

Each worker remains single-thread BLAS. Exact Cholesky is retained. Three independent support teachers add about three two-thirds-sized solves per recursive step; per-target geometry doubles the work. No actual dataset training was run by the implementation agent. Runtime and competition behavior must be measured by the controller. Six tiny tests check copied controls, held exclusion including label-perturbation, selection trajectory isolation, analytic derivatives, PSD and masking, shared step selection, and saved-model consistency.

Algorithm basis remains the author [RFM paper](https://arxiv.org/abs/2212.13881) and [official implementation](https://github.com/aradha/recursive_feature_machines). The held-gradient supervision and task-specific wrapper are local proposed changes, not claims of a verified improvement or full xRFM reproduction.
