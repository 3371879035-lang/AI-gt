# V9–V11 invalid evidence audit

These runs are preserved as implementation diagnostics only. They are not lawful scientific results and must not guide model selection or candidate generation. The remote driver uploaded a full dataset containing `y`; the parent process read outer labels to compute `RESULT.json`. `outer_valid_labels_in_workers=false` does not make the labels physically absent. V10/V11 also pooled rewards across dev folds, allowing fold feedback contamination. No ZIP was produced.

Corrective contract: per-dev remote capsule contains only outer-train labels and fit/query parent predictions; outer-valid labels remain local and are scored after retrieval. Program replay pools are per-dev, never global.
