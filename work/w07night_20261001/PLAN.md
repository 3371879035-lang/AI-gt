# Authorized overnight continuation, 2026-10-01, Shanghai

Deadline 10:00 Asia/Shanghai. Current deployment best W07b TrainCal 96.5130 (user receipt), source 83cd9bb. No competition upload, no paid API/GPU/large runner, at most four standard Actions workers. No source-branch writes by training jobs. All code and tests pass locally before an atomic source+request commit. A single cloud admission test including a real small fit and checkpoint reload gates the fanout.

Execution:
1. Verify old G0 artifacts and training-data hashes; preserve nested fit/query isolation.
2. Build fold-local W07b-family research proxies with all 19 archived member identities and exact 7/16 index sets, not an obsolete six-member parent. Historical baseline B includes 0.5*(E290-E205) in addition to blended MDV2; do not silently call B MDV2. Fold-local fits are NOT original full-training checkpoints. Calibration is re-estimated only from each fitting side's OOF prediction difference to its T2 reference, never from evaluation rows. Reused historical folds/member selection are development, not independent confirmation.
3. Compare bounded direct residual, conditional-PC zero/three-step and Attention conditional-PC zero/three-step, with two fixed seeds. In conditional PC the residual is part of the input-generating latent state and is clamped during a training auxiliary objective, free at test time; not consensus of residual proposals. Save checkpoint, zero-step ablation, per-step energy, target metrics and negative results. Model parameters never change during test inference.
4. New evidence is archived per run. Scheduled reviewer reads actual results hourly, then may write at most two evidence-justified structural children; no automatic claim that a config sweep is autonomous research. No independent policy-superiority or noise-floor claim. Existing predictor controls and parent fallback stay.
5. 10:00 report: actual completed/failed training, parent audit, measured gains, limitations. Never convert development predictions into a submission ZIP.

Rulings:
- No exposed Dot-control action was found; do not claim this workflow is running inside Dots. Workflow-completion callbacks into this chat are not available; hourly reviews are distinct from immediate programmatic evaluation.
- A metadata update with zero diff was the verified cause of the last stale-deadline failure. Tests now use the session file and check both boundaries; production and tests are verified together, without changing old evidence.
- Deployment B's historical epoch correction is preserved structurally; cached G0 MDV2 and six experts are reused as nested development fits, not mislabeled exact official W07b reproductions.
