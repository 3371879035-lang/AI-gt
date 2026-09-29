# PC + Attention one-night implementation and research plan

Goal: run a bounded, evidence-driven comparison of task-trained predictive coding with and without error-precision Attention, relative to a correctly nested six-seed T2 recipe proxy.
Architecture: shared nested parent packs; five mechanistic controls; paired child seeds; per-fold results and raw curves; hourly research-agent review before any next generation. Python is the executor, not an autonomous code-writing learner.
Tech: Python 3.13, CPU PyTorch 2.10, pinned scientific packages, standard GitHub Actions.
Spec and authority: user's approved two protected research lines and source `33b22b95d0b790ad8ba1c8948809cadc032d69d8`; read `SUPERVISOR.md` before continuing.

## Global constraints
- Official T2 322-row file is immutable; freshly trained fold proxies are separate, not bitwise reproductions.
- Source reference for latest PC failure: `codex/round41-predictive-coding@aa0814f7a3fb7670e5bd921e30fe61bed1deb41b`.
- Round41 lowered feature energy but did not improve historical MDV2 Time; its T2 experiment was blocked. Do not repeat it as a new successful model.
- Raw residual MLP is not MDV2; assemble `.75*V20Y+.25*raw` first, then half-blend six Product experts.
- No outer-validation labels or inner-stop labels leak into their corresponding parent fitting rows.
- No test labels, no unverified chronological joins, no automatic competition upload, no new paid APIs or rented GPU.
- Runs use account's existing standard Actions allocation/billing, not the user's local computer.
- Stop new generations at 2026-09-30 06:30 Shanghai; hard stop 08:00 Shanghai / 09:00 Tokyo. Max generations 0,1,2; two engineering repair retries total.

## Review focus
1. Correct target composition and frozen identity; float32 roundtrip must not manufacture gain.
2. Inner OOF and inner-stop parent isolation, not only outer-fold isolation.
3. Partial latent-state gradients, fixed inference parameters and query order independence.
4. Reconstruction energy is diagnostic, never a substitute for target accuracy.
5. Paired seed ensemble and all negative outcomes; reused folds are not fresh confirmation.

## Implementation tasks
- [x] Write and observe failing contract tests, then implement split/compose/deadline/unknown-reward checks.
- [x] Implement task-trained two-level latent refinement, with bounded additive group precision as an optional mechanism; finite-difference check state gradients.
- [x] Implement shared eight-job parent construction per outer fold: outer prediction, inner-stop prediction, three outer-training OOF and three inner-training OOF.
- [x] Implement five arms x two seeds x two outer folds, model snapshots and exact paired composition.
- [x] Run 11 boundary tests and five synthetic 5-epoch training/reload smoke checks. These are engineering checks, not competition results.
- [ ] Publish source and request; verify Actions really started.
- [ ] Register finite hourly research review and a final morning summary.
- [ ] Read actual paired-fold results, author a feedback-justified structural child, or record why no further child is justified.
- [ ] Additional seed/deployment audit before any new competition ZIP; preserve T2 throughout.

## First-generation questions
Ordinary residual is the baseline for extra capacity. PC K0 versus PC K5 isolates refinement. Attention-PC K0 versus K5 tests whether observation-conditioned bounded precision helps inference. Attention does not use QK output routing. All arms train original-scale Time MAE; inference has no true Time feedback. Initial correction head is zero; modified Time remains within exp(+/-0.04) of its parent by model construction.

## Feedback and scope
New generations must bind hashes of both preceding completed fold reports and change model source with a documented structural hypothesis. The source-hash gate alone cannot establish novelty; the scheduled agent must inspect the actual diff. Descriptive realized-job replay is not a full Dream-RSI implementation, not calibrated noise-floor estimation and not evidence of policy superiority. Use the measured feedback to change the next hypothesis, not a prewritten parameter menu.
