# V12 exploratory note — NOT a candidate

A post-hoc analysis across the already-evaluated V10/V11 fold sets tested only the final Iron blend weight while keeping the V10 latent-family prediction fixed.

Across 15 historical folds (v10audit, v10audit2, v11audit):
- V10 weight 0.50: mean gain vs fold-local V7A ~ +0.05199; worst +0.00378; 15/15 positive.
- weight 0.60: mean ~ +0.05337; worst +0.00516; 15/15 positive.
- weight 0.65: mean ~ +0.05363; worst +0.00508; 15/15 positive.
- weight 0.70: mean ~ +0.05356; worst +0.00451; 15/15 positive.

This suggests a shallow local optimum around 0.60–0.65, but these folds were already exposed during previous research. A fresh-seed audit was started with weight 0.65 frozen beforehand, but building five new full V7A anchors exceeded the execution window before any fold metrics were produced.

Therefore:
- **No V12 score exists.**
- **V12 is not a submission candidate.**
- V10 remains the preferred unscored candidate.
- If revisited, resume only with a genuinely fresh fold set and do not tune the weight on that audit.
