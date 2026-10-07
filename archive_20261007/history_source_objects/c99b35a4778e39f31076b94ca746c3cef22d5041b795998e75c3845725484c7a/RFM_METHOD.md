# FIT-only Recursive Feature Machine: new metric-learning origin

This is an independently written NumPy/SciPy implementation. It uses no external weights, training data, model API, or teacher. Reading a paper or its author's algorithm does not import its pretrained information.

Primary sources checked on 2026-10-02:

- [Radhakrishnan, Beaglehole, Pandit, Belkin: original RFM paper](https://arxiv.org/abs/2212.13881).
- [Original author implementation](https://github.com/aradha/recursive_feature_machines).
- [Beaglehole's xRFM algorithm specification](https://github.com/dmbeaglehole/xRFM/blob/main/ALGORITHM.md).

The core change is a learned full PSD Mahalanobis metric. For normalized FIT inputs z, a kernel predictor learns the two normalized outputs. The average gradient outer product of that actual fitted predictor on FIT points updates M. A full 22x22 M can rotate correlated feature directions; it cannot be represented by 22 independent length scales. We test this explicit difference against a diagonal AGOP and a fixed metric control. This is a new structural experiment, not evidence that it already improves the competition score.

The implementation fits an affine mean plus exact kernel-ridge residual. Kernel choices are Laplace exp(-sqrt(delta^T M delta)/L) and RBF exp(-delta^T M delta/(2L^2)). A Laplace self derivative at distance zero is omitted. The metric update is trace-normalized AGOP with a fixed 3% identity shrinkage floor. This affine mean, normalization, and shrinkage are local modifications; the file does not claim to reproduce every detail of the paper or its tree extension.

Four candidate mechanisms: fixed kernel, diagonal AGOP, full PSD AGOP, and full PSD AGOP with joint log target coordinates. The coupled option fits c solely from FIT covariance and predicts log(I/meanI)-c log(T/meanT) together with log(T/meanT), then decodes Iron using predicted Time. No test Time or Iron appears in this operation. Laplace/RBF define distinct function smoothness; layer widths or seed loops are not claimed as structural exploration.

All preprocessing, bandwidth, affine coefficients, residual solve, AGOP gradients, and target coupling use FIT only. Selection labels and features may compute scores and select the recursion step; they cannot change any learned trajectory. When fixed is supplied, selection is completely ignored. A separate blind query is only passed to predict after its recursion count has been frozen. The curves log both local scores, their gap, metric eigenvalues, off-diagonal mass and real metric change. Repeated development folds are still reused evidence, not a new pristine holdout. Kernel ridge interpolation or an improved training score is not sufficient to claim generalization.

API: create(cfg).fit(x, y, selection=(sx,sy), fixed=None, seed=0) returns steps, curves, parameters. steps counts actual kernel fits; the first fit has identity M. fixed may be an integer or {"steps": n}; mode=fixed always has one fit. predict(x) returns finite positive n-by-2 Iron/Time values. Pickle preserves fitted parameters and predictions offline.

CPU plan: each fit forces BLAS to one thread with threadpoolctl. Exact kernel/Cholesky is used, avoiding a random Nyström bottleneck at <=2754 rows. A 2754-square float64 array is about 61MB; Cholesky and temporaries can use a few hundred MB per worker. Complexity is O(iterations*n^3) for solves plus O(iterations*n^2*d) for kernels/gradients. Gradient blocks are 256 rows. Full FIT should be scheduled only with sufficient free RAM, and expected wall time must be measured by the main runner rather than invented. Engineering tests use 36 synthetic rows and are not competition evidence.
