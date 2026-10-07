# R06 exact-backbone residual: independent development review

Scope: the completed 18-job development batch only (dev0/dev1/dev2, two seeds, current-reference + exact-control + sparse-residual). No new training, confirmation predictions, or competition test data were used in this review. Run `D:\python\python.exe work/structural_dream_20260927_r05_diagnostics/r06/verify.py` to reproduce the saved `RECEIPT.json` checks.

## The intended comparison is implemented correctly

For all six development fold/seed cases:

1. The candidate's final-main evaluation predictions exactly equal the exact-control predictions and the current champion reference predictions. Its final-main fitted-training predictions also exactly equal both controls.
2. The final-main fitted state hash equals the control's fitted hash, and the before/after hashes remain identical through residual training. The nested inner main is independently frozen and its before/after hashes also match.
3. Residual inner-fit and inner-stop indices are disjoint and cover the outer training set. The nested main's training and epoch-selection sets are contained exclusively in residual inner-fit rows, cover that subset, and exclude all residual inner-stop rows. Mapping these indices to the original official training table excludes all outer evaluation rows.
4. The source path is hash-bound to the actual current ProductAugmented implementation. All frozen protocol-input hashes, batch-source hashes, and prediction hashes match. Evaluation features/labels are not accepted for fitting or epoch selection by the adapter; saved flags and source structure agree.
5. No multiplicative-correction clipping occurs in inner or full stages, on fitting or evaluation rows. Largest outer absolute log correction is 0.032850, and largest full-training value is 0.036013, far below the numerical clamp at 5.
6. The dev0/260928 residual correctly selects zero epochs. Both final evaluation and fitted-training outputs are exactly identical to current control, with zero residual optimizer steps. Zero initialization preserves the base function as intended.

Existing source tests additionally check that perturbing outer inference inputs cannot change fitting or stopping, and that changing residual stopping labels cannot enter nested main fitting/epoch selection. This review read the recorded tests and source rather than launching another training test run.

This is therefore a true experiment on corrections to the existing effective backbone, not another approximate recreation of that backbone.

## Performance and what it means

| Deployed two-seed model | Pooled development score | Delta versus current reference |
|---|---:|---:|
| Exact control | 96.292033 | 0 |
| Frozen sparse residual | 96.290552 | -0.001481 |

Fold deltas are +0.002006, -0.008525, +0.002003. These are repeatedly used historical development rows. The pooled deficit is small, but the candidate has not beaten its current reference on the development aggregate.

| Fold / seed | Residual epochs | Control train Time WMAPE | Candidate train | Control outer Time WMAPE | Candidate outer |
|---|---:|---:|---:|---:|---:|
| dev0 / 260927 | 44 | .034531 | .034063 | .038544 | .038401 |
| dev0 / 260928 | 0 | .034783 | .034783 | .038776 | .038776 |
| dev1 / 260927 | 6 | .036182 | .036050 | .036168 | .036322 |
| dev1 / 260928 | 77 | .036251 | .035131 | .036066 | .036495 |
| dev2 / 260927 | 61 | .034738 | .034248 | .036953 | .036874 |
| dev2 / 260928 | 12 | .035957 | .035911 | .037949 | .037934 |

The table concerns the raw Time expert. The deployed score additionally combines this expert with fixed half-MDV2 predictions, so raw expert error differences need not equal the deployed two-seed score changes.

Training errors improve in all five nonzero-residual cases. Outer Time errors improve in three, worsen in the two dev1 cases, and remain unchanged for the zero case. The strongest dev1 training gain is also the longest residual fit there: seed260928 learns for 77 epochs, improving training WMAPE by 0.001120 while worsening outer WMAPE by 0.000429. Thus freezing main parameters removes main drift but does not eliminate residual overfitting.

The nonzero expert correction magnitudes are modest: mean absolute changes of 0.114–0.963 minutes per sample, before the fixed 0.5 deployment weight. This candidate is not producing the large uncontrolled shifts observed in earlier dense Attention experiments. Modest changes can still be wrong, as dev1 demonstrates.

## Recommendation for the already-frozen comparison

A single comparison of this fixed structure and its exact reference on the reused historical confirmation set is reasonable: two development folds show small gains, the aggregate deficit is tiny, the backbone identity and data boundaries are verified, and this is a materially cleaner mechanism test than repeating optimizer tweaks. The development result alone should not mechanically disqualify it.

That recommendation is permission to measure an already-specified alternative, not evidence it will improve competition performance. Freeze its two seeds, mechanism, sparse graph, stopping rules, and fixed deployment weights before looking at confirmation; compare to the same reference, then do not tune it against that confirmation result. The reused confirmation set cannot become a fresh holdout or a guaranteed online score forecast.

Maintain the current official best of 96.5067 and the previously prepared submission candidate until actual evidence supports a final submission choice. This review does not promote the R06 candidate and does not require another parameter sweep.
