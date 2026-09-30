# 2026-09-30 daytime continuation through 19:00 Asia/Shanghai

User authorization: continue the previous G1 and T2 plans with independent parallel research islands until today 19:00. New authorization supersedes the previous night's expired time window; no previous result, split, or score is overwritten.

## Scope and boundaries
- Branch: research/daytime-t2-pc-20260930, based on dad340056eaca4d3fdb91af5d727770ab8a099ef.
- Preserve main, codex/massdream-v2, night evidence, official T2 and its 322-row CSV.
- Real G0 feedback source: work/pcnight_20260929/reports/review_g00.json. G0 mostly selected epoch zero; iterative input reconstruction failed to improve target accuracy. The following task-space child is based on that failure, not a pretense that G1 already ran overnight.
- Reuse both verified G0 parent artifacts from run 36594521963. No unnecessary parent retraining. Every parent pack, component prediction hash, index mapping and inner-stop exclusion is checked again.
- G0 parent objects are six-seed research proxies, NOT bitwise original T2 deployment predictions.
- No test labels or platform scores in fitting, no automatic competition submission. No new paid services, larger runners or GPU. Standard GitHub Actions uses the existing account allocation/billing. Maximum 3 simultaneous jobs, 30 minutes per job, maximum one screening and one predeclared confirmation workflow initially. No duplicate deterministic T2 confirmations.
- No new workflows after 18:00; worker deadline 19:00. Every epoch checks deadline; workflow process timeout also enforces remaining time. 19:00 report stops the session rather than extending it.

## Actual research changes
1. PC island: direct bounded task-residual prior; four observed input groups make small Time-residual proposals. Latent state is now the scalar log-Time correction, not reconstructed raw sensor features. Train actual original-scale Time MAE through state updates. Controls: prior only, quadratic consensus, pseudo-Huber consensus.
2. Attention-PC island: the same task-space quadratic/robust consensus, with bounded normalized precision based on observed group summaries and current proposal disagreement. No historical QK/output token routing. Compare with island 1 under identical rows and seeds.
3. T2 island: honest OOF expert correlations and predeclared 2/4/6 plus leave-one-out diagnostics; fit global MDV2/Product blend and seven-member nonnegative LAD weights within an L1 neighborhood of original T2 weights. Select against anchor only on inner stop, then refit on outer-training OOF. This is new meta-model fitting, not new Product expert training. Further Product structure edits require those diagnostics and history deduplication first.

Quadratic scalar consensus has a closed-form weighted-fusion solution. The code reports that control: do not claim repeated weighted averaging is a uniquely powerful predictive-coding mechanism. The robust alternative is a separate prespecified energy hypothesis; it is not said to be discovered later by a model.

## Evaluation and feedback
Screen PC seeds 2026093001/2026093002. Confirmation seeds, only if justified: 2026093003/2026093004. Two reused folds dev0/dev1 are development, not independently untouched validation. Use pooled absolute-error sums and label sums, not the mean of unrelated fold scores. Require directional/seed replication before considering a candidate; a tiny positive ensemble of parent fallback plus one negative seed is not a structural success. Parent fallback remains available at epoch zero. Keep best trained-epoch diagnostics rather than falsely concluding no training occurred.

Runner executes finite prewritten hypotheses; the external scheduled agent reads new evidence and proposes next mechanisms. That distinction is mandatory. Historical replay cannot supply unknown candidate outcomes. No full Dream-RSI/RRSI or calibrated noise-floor claim.

## Execution record
Tests were written first and failed for missing implementations; contract/model/simplex tests then passed. Parent packs were independently loaded with all hash/index/leakage checks. Local T2 screening showed high expert residual correlations (approximately .967-.991 across pairs) and both new blends falling back to original weights on inner-stop comparison. These local results are not official scores. The cloud repeats this finite job with evidence artifacts; repeated computation is not a new experiment.
