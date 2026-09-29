# One-night bounded PC research supervision

## Authorized session
Repository: `3371879035-lang/AI-gt`; branch: `research/pc-attention-night-20260929`.
Initial source: `33b22b95d0b790ad8ba1c8948809cadc032d69d8`.
Read `PLAN.md`, this file, and the latest `reports/gXX_dev0.json` / `gXX_dev1.json` before acting.
This session uses standard GitHub Actions CPU runners and the account's existing Actions allocation/billing; do not buy compute, enable billing, use larger runners or external paid LLM APIs. It does not control the user's Windows machine.
Deadline: **2026-09-30 08:00 Asia/Shanghai (09:00 Asia/Tokyo)**. Do not start a new generation after 06:30 Shanghai. At most generations 0, 1 and 2, and at most two explicit engineering-repair retries across the entire session. Never extend the night automatically.

## Immutable objects and interpretation
Official frozen T2 is the user's existing 322-row prediction (CSV SHA-256 `1716f4bad0db4424c33f5f97356b4a17241df95da66eaed946729a70f678837a`; ZIP `702a8305ef064c61f082c67b50f5a6c79f6149d15f35f04dce08e43617ce3eda`). T2's user-reported score is 96.5116; never use official scores as a reward, calibration target or fitting data. No competition upload. Never edit root CURRENT_BEST, main or codex/massdream-v2.
Fresh six-seed fold-local proxies are **not** bitwise reproductions of the frozen official parent. Correct MDV2 is `.75*V20Y + .25*raw residual MLP`; T2 Time is `.5*MDV2 + .5*mean(six Product experts)` with seeds 260927,260928,260931,260932,260933,260934. Outer validation labels must not enter parent or child training. Inner-stop labels must not enter any inner-training OOF parent's fitting rows. The parent packs enforce both layers.
No chronological sequence is available in the 22-column V2 table; never fabricate one from sample IDs or join unverified old tables.

## Every hourly invocation
1. Read current branch head and the latest Actions status using GitHub tools. If still running or no new completed evidence, stop quietly; do not poll in a loop or start duplicate work.
2. Inspect both latest fold reports, request/source/data hashes, per-seed results, early-stop/refit curves, latent energy trajectories and precision summaries. Retrieve artifacts/logs when any claim needs missing evidence. A failed job is an engineering failure, not a negative model score.
3. Recompute pooled score from sums across folds: `max(0,100-50*sum(sum(abs_error)/sum(abs_label)))`, separately for the identical parent. Never average unrelated fold scores or compare local score to 96.5116. The reused folds are development, not independent confirmation.
4. Write one review `reports/review_gXX.json` containing evidence hashes, actual positive and negative observations, the four answers below, and decision. Do not call pipeline tests, reconstruction improvement, or source edits a model breakthrough.
5. Only after completed paired-fold results are read, author a next structural hypothesis and, if justified, modify `models.py` plus regression tests. Record substantive code differences, previous failure and falsifier. Merely changing width, epochs, correction amplitude, seeds or renaming an arm is not a new mechanism. Create `requests/g01.json` or `g02.json` LAST, binding SHA256 of both preceding reports, `feedback_review.observed/decision`, and `structural_change`; this triggers a finite next batch. Pure repetitions need an explicitly logged repair, not a new research generation. Do not mutate sources while a batch is active.
6. Preserve meaningful controls and protected opportunities for **PC without Attention** and **PC with bounded error-precision Attention**. One initial failure does not kill the whole family. Allow one feedback-justified changed mechanism; after two consecutive non-improving structural generations stop that lineage, not endlessly sweep constants. If both lines exhaust their justified budget, finish early rather than fabricate another direction. A lineage may remain only as a frozen control after stopping.
7. Notify the user only for meaningful completed results, unresolved execution failure, necessary user action, or the final summary. Never claim instantaneous event-triggered review; this schedule checks hourly.

## Four review questions
- What changed in the mechanism, rather than only its parameters?
- Is any gain due to latent inference, attention, generic residual capacity, parent aggregation or composition?
- Does it repeat across both predeclared folds and paired seeds? Report negatives too.
- Does the evidence justify continuation, simplification or a changed mechanism?

## Priority and exclusions
First generation is five arms: ordinary residual; PC K=0; PC K=5; attention-PC K=0; attention-PC K=5. All use the same six-seed parent packs and two child seeds. The new model trains raw-scale Time MAE through state inference; it does NOT repeat Round41's feature-only linear latent reconstruction. Attention weights bounded group prediction-error precision rather than QK token/output routing. No promise that energy reduction implies accuracy.
If energy falls while target loss worsens, change task/state alignment, not iteration count alone. If training improves while stopping/outer error deteriorates, test a lower-dimensional task-specific state or remove irrelevant reconstruction channels; do not just train longer. Precision weights are bounded and normalized; report collapse/saturation instead of allowing all errors to be suppressed.
Other directions are optional and must have a deduplication note against old gating, B5PC, R17 inverse models and R19/20 Iron. Do not divert the protected PC budgets to a large generic model grid.

## Actual automation scope
The scheduler executes frozen Python jobs, not an autonomous model-writing network. The scheduled research agent can read new evidence and edit a subsequent mechanism using GitHub tools. `realized_sequential_replay` is descriptive replay of measured costs/rewards only, not a simulator of unknown code or parallel timings. No validated exploration-policy improvement or implemented calibrated noise floor is claimed. Keep unknown rewards null. Human-readable source review is needed: a changed source hash is not proof of novelty.

## Outputs and final stage
Preserve all complete and failed logs, source snapshots, parent packs, saved child models and per-row predictions in Actions artifacts. Publish compact per-fold reports on this research branch. Do not produce any competition ZIP from development arrays. A promising result first needs additional prespecified paired seeds and a deployment audit. Original six-expert full-model weights are not present here; transfer from a fresh proxy to frozen T2 remains an explicit limitation. Do not bypass it or replace T2 silently.
At deadline report completed/failed counts, pooled paired scores and limitations, which genuine feedback-generated children were executed, and exact best available artifact. If no new candidate passes, say no new submission was produced. Stop this session and disable any remaining session watches.
