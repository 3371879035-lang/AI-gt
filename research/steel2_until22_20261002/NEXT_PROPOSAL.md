# Next research proposal; not yet implemented or queued

REVIEW_05 binds actual feedback from all9 relation-context experiments. Pair values improve their geometry-only control across3 folds and jointPC improves same-checkpoint K0 across3 folds, but every resulting predictor loses to W07. Later supervised training lowers its training loss while worsening selection. This supports testing a different learning signal, not more of this same recipe.

Next hypothesis: learn a stable feature-relation representation before fitting noisy OOF residuals. Pretrain a randomly initialized encoder via whole-field masked reconstruction using only the current stage's supplied fit inputs. All encoded channels belonging to one original numeric field must be masked together; otherwise piecewise channels reveal the hidden field. spout is nominal; no invented row order or time. No selection/query inputs participate in this pretraining.

After pretraining compare frozen encoder + learned pair-value Attention, jointly adapted encoder + true jointPC, and frozen random-encoder control. Keep genuine fit-only residual context and self exclusion. Use fixed pretraining budget, inner-only supervised epoch selection, and newly initialize/pretrain on the outer refit fit subset; never reuse a larger deployment/pretraining checkpoint in validation. Test field-group masking, no query influence, body/PC gradients, fixed refit and save/load before freezing. Keep source snapshots immutable and respect live CPU/RAM admission.

This is proposed architecture/supervision work, not trained, not a candidate and not an accuracy claim. Codex should judge this hypothesis against any newly available evidence during the next half-hour review and may replace it with a more justified independent origin. Do not simply run a fixed hyperparameter rotation. The idle executor awaits that frozen proposal; the research supervisor remains active until22:00 handoff.

## Implementation status update

At the next supervision check, Codex implemented masked_context.py and denoising_training.py, verified6 engineering contracts, and froze BATCH_06_PROPOSAL. Twelve jobs were queued with an added adapted-encoder non-PC control to isolate PC effects. This supersedes the earlier planned-only status above; accuracy remains unknown until actual results. No pretrained external weights or query inputs were used for feature reconstruction.
