# Full deployed pipeline: reviewed evidence and next experiments

Six fresh full-pipeline crossfits succeeded. MDV2 Time reproduces the previous
six crossfits exactly (max absolute difference 0). Both original outer-training
subsets are covered once, with 1376 and 1377 rows. They overlap and have been
reused throughout research; this is not an independent final test.

The reviewed `PIPELINE_RESIDUALS.png` and numeric JSON show:

- MDV2 and Product Time error correlation is 0.93783 / 0.93099. Error signs agree
  on 89.61% / 89.83% of rows. Simply adding another similar expert or adjusting
  its mixture is unlikely to explain the shared error; this is a hypothesis,
  not an impossibility proof or a measured noise ceiling.
- Iron and Time final residual correlation is 0.33954 / 0.33957. This can reflect
  omitted shared signal or shared noise. We cannot use the other true target
  at inference. We must test whether legal inputs predict a common component.
- Both target residual medians are close to zero. A global bias correction is
  not the main diagnosis.
- Absolute error correlations with nearest-neighbour distance, five-neighbour
  distance, robust radius and marginal tail coverage are between -0.048 and
  0.057. This check does not support prioritizing a coverage gate.
- Descriptive feature-bin patterns vary between the reused folds. No single
  screened feature is declared discovered physics or a validated predictor.

Next batch, authored after those observations:

1. Fit a low-dimensional common correction to the two **final mixture** OOF
   residuals, with a full-rank correction using the exact same basis as its
   control. Fixed regularization, no outer-score tuning. Fresh final pipeline
   prediction plus this correction is evaluated against the existing local
   pipeline. This is a new use of the complete two-target residual supervision
   inside the existing residual-model family, not a new mathematical family.
   Falsifier: common rank restriction fails to beat independent correction or
   gains occur only on fitted rows/one fold.
2. Keep the current sample-conditioned Attention architecture and change its
   training mechanism: impose consistency on midpoints between nearby fitting
   samples with the same spout. Inner-stop rows never construct these neighbours.
   These synthetic feature points supply a smoothness assumption, not newly
   observed target labels. Compare to the exact local R24 Attention parent and
   the Product strong baseline. Falsifier: consistency lowers curvature/training
   error but not matched held-out error, or cannot recover the parent's gap.

Both are uncertain experiments. Neither residual correlation nor smoother
Attention is itself evidence of a higher competition score. Completion feedback
will be read before creating a descendant or deciding to pivot.
