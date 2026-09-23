# RSI method tournament — 2026-09-23

This local tournament adapts several RSI/search frameworks to the same round-2 tabular prediction archive. These frameworks are search policies, not predictors, so each is represented by the candidate recipe surfaced by its search principle.

Fresh IID comparison against official V6 (96.3848), using 9 newly generated local splits:

| Method | Candidate | Wins vs V6 | Mean score gain | Worst gain | 95% LCB |
|---|---|---:|---:|---:|---:|
| SBCO | SBCO_w50_c35 | 9/9 | +0.005798 | +0.000804 | +0.002807 |
| MGM | MGM_latfam_w50 | 8/9 | +0.007004 | -0.002863 | +0.002078 |
| ShinkaEvolve | Shinka_pop | 7/9 | +0.005550 | -0.006742 | +0.000480 |
| DGM | DGM_joint15 | 7/9 | +0.004020 | -0.005437 | -0.000547 |
| DGM aggressive | DGM_joint25 | 6/9 | +0.005635 | -0.010116 | -0.001993 |
| AlphaEvolve / STOP-style nonlinear mutation | nonlinear15 | 5/9 | +0.000497 | -0.010813 | -0.004264 |

Additional observations:
- SIFT-style cheap screening with only the first 2 splits had Spearman rho ≈ 0.939 versus the 9-split candidate ranking.
- HGM-style clade analysis assigns more future-search budget to the joint/archive clade than the nonlinear-target clade.
- RRSI promotion rules prune the unstable DGM/AlphaEvolve candidates despite attractive best-case gains.
- Modular/block-coordinate search identifies target representation + ensemble weighting as the strongest currently validated block.

The top two promotion candidates are frozen separately as V7A and V7B.
