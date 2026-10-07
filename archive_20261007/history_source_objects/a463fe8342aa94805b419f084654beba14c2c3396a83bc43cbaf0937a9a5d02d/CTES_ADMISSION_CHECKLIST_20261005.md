# CTES/DPSR admission checklist

This file is an admission contract, not a training result.

1. Rebuild the E235 fold parent from the recorded fit-only recipe. Verify the exact parent output on each saved yardstick fold before creating any token.
2. Generate expert tokens in a nested manner: inner OOF tokens for rows used to fit the CTES head; fit-trained experts for FIT-B/outer-valid features. Never train a token head on an expert's in-sample prediction without an OOF boundary.
3. Bind every expert source, recipe, fit index, checkpoint and preprocessing statistic by SHA256. Store the token matrix hash and feature-name order.
4. Freeze one grammar group before scoring: gated pooling vs one-head attention, bottleneck 8 vs 16, FiLM vs low-rank target query. Do not add a width/seed/epoch menu.
5. Keep a parent-token identity control. Its output must reproduce the exact E235 parent; it is a control and initialization anchor, not a candidate.
6. Workers receive only outer-train labels and unlabeled valid features. Valid labels are opened by a separate scorer after workers have exited. Test rows are not involved until a three-fold gate passes.
7. After each complete group, write a decision record. A dual-positive group may deepen; one-target-positive or dual-negative groups branch to an untried grammar category. Four complete failed categories change the method family; they do not end the overall research window.
8. Candidate export requires all three outer folds positive on both iron and time and a matched-control variability check. Otherwise preserve the result as research-only.

