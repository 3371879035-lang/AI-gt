# R23 training-only residual diagnosis

No model training, outer-fold scoring, or official-score reward was used here.
`diagnosis.py` reads R22 MDV2 Time `full_oof` predictions and the matching outer
training rows. It writes source, row, input, target and OOF prediction hashes in
`DIAGNOSIS.json`. It does not have Product OOF or Iron OOF predictions: these
results therefore cannot describe the deployed mixture or cross-target errors.

dev0 has 1,376 rows, dev1 has 1,377; 688 are shared. Each calculation excludes its
own outer validation rows. The other fold's training set can contain those rows,
so the resulting proposal menu is not globally held out from either historical
development fold. Even nonoverlap subsets share teachers' training data. None of
the following is independent validation; these already reused folds remain
development data. Median-split screening inspected 231 possible pairs and keeps
cells with at least 40 rows. Selection among many pairs is a major limitation.

MDV2 Time OOF residual is `y - prediction`. Its MAE is 4.74380 / 4.92198 and its
median is −0.02184 / −0.05206. Overall calibration alone is unlikely to explain
the remaining error, while local patterns can still exist.

| Pair | dev0 contrast | dev1 contrast | dev0 nonoverlap | dev1 nonoverlap |
|---|---:|---:|---:|---:|
| pig × consumption | +2.025 | +1.759 | +2.322 | +1.096 |
| furnace_top_temp_avg × furnace_throat_temp | −2.009 | −1.424 | −3.289 | −1.366 |
| hot_air_temp × fuel_rate | +2.644 | +1.591 | +0.754 | +0.405 |

Contrast is the four cell residual medians `m00 - m01 - m10 + m11`, in Time
units. It is a descriptive interaction diagnostic, not an estimated prediction
gain or a test of conditional independence. Nonoverlap medians are recomputed
within that subset. Full cell counts and all screened pairs are retained.

The current Product expert's ten inputs omit `pig`, `consumption`,
`furnace_top_temp_avg` and `fuel_rate`. These observations motivate a precise
missing-relation experiment; they do not establish a previously unknown physical
law. Older all-pair splines, 51 projection recipes, 24 operating-region recipes,
and symbolic expressions already explored general interactions. Their complete
historical source archive is not present in the reviewed directory, so absence
of a current code hit cannot establish exhaustive novelty.

The concrete menu, parentage and falsifiers are also machine-readable in JSON:

1. **Product relation descendant.** Add these four columns, with a 14-input
   univariate/old-three-pair control. Candidate adds the three listed pair
   channels. Parent is ProductAugmented; this is a specific descendant, not a
   new family. Failure to beat the expanded-feature control falsifies the
   proposed benefit of these pair channels.
2. **Typed relation Attention.** Tokenize each pair as factor values, product,
   squared difference and pair identity before cross-pair Attention. Night/R04
   already append scalar product tokens: merely adding scalar products would
   repeat them. A same-token sum/mean pooling control is necessary to attribute
   any gain to Attention. Parent is the relation-sum child, with R04/R14 as
   Attention ancestry. If pooling does as well, Attention-specific benefit is
   unsupported.
3. **Independent relation-token root.** Direct dual-target fit with no teacher,
   inherited predictions, or blend. This preserves an independent starting
   point but shares the preceding representation mechanism; it must not be
   counted as a separate novel mechanism. Compare same-token pooling and target
   errors. Weak direct accuracy cannot be renamed success by reducing blend
   weight. Evidence for this root is weaker than for a missing-relation child.
4. **Empirical-support projection, deferred.** R21 subtracts evaluations on
   zero-centered coordinate axes. Instead, freeze a training additive basis B
   and remove `B(x) pinv(B(train)) g(train)` from the correction, with gradients
   through reference outputs. This removes functions explained on training
   support, not global statistical dependence. Parent is R21/R14. Compare the
   identical correction with projection off; numerical instability or no
   matched generalization gain falsifies this implementation. Rank sweeps on
   outer scores would not repair that failure.

An additional protected independent-root proposal discussed with the root agent
is a difference of max-affine surfaces: `log y = linear(x) + max(Ax+a) -
max(Bx+b)`. A one-piece version is the affine-log control. Competitive hard-max
surfaces differ from R17 soft trees and R18 leaf-local slopes; no max-affine
implementation was found in the reviewed code. Historical generic projection
coverage prevents an exhaustive novelty claim. This is deliberately exploratory:
the residual table does not establish that hard-max surfaces are the right bias.

Rejected duplicates include generic learned projection, region modulation,
R12/R13 cross-sample residual memory, R14/R15 selected feature graph, R16 spout
readout, R18 local slopes, R20 third-order products, and R21 axis-anchor
projection. New relation descendants must be labeled honestly rather than
renaming one of these as a new family. Official best remains a separate artifact
and was not parsed as a reward by this script.

Reproduce using `D:\python\python.exe -X utf8 -B
work/agent_dream_20260927_v7/diagnosis.py` from the isolated workspace. The script
performs descriptive NumPy calculations only; its successful execution does not
show a trained model improvement.
