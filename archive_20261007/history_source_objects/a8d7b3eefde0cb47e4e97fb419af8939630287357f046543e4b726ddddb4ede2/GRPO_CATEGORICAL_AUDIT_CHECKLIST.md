# GRPO categorical-graph-search adaptation: correctness checklist

Date: 2026-10-05 (Asia/Shanghai)
Status: design/audit note only; no training, candidate ZIP, or submission.

## What is borrowed from DeepSeekMath

This adapts the published Group Relative Policy Optimization (GRPO) objective from DeepSeekMath, arXiv:2402.03300, Section 4.1.1. The paper samples a group of outputs from the old policy for the same prompt, normalizes group rewards to obtain a relative advantage, uses the clipped old/new-policy likelihood ratio, and adds a KL regularizer against a reference policy. It removes the PPO value/critic model. The paper's original setting uses a language model and a reward model; this project must not copy its web corpus, pretrained weights, or test/official feedback.

## Proposed finite action space

The policy is a small categorical graph grammar, not a language model. A prompt is an outer-training fold capsule and a frozen parent recipe. An episode emits a fixed-length graph specification from masks such as:

- choose one of a predeclared set of source-backed feature views;
- choose one fixed interaction family;
- choose one decoder type from a short audited list;
- choose a fixed shrink/clip option only when it is part of the predeclared grammar;
- emit STOP/REJECT when no branch is justified.

Every graph is compiled by a deterministic builder. The builder must reject unknown operators, duplicate nodes, data-dependent feature selection, and any action outside the frozen grammar. The policy cannot write arbitrary training code or invent a feature name.

## Reward contract (actual rewards only)

For each sampled graph, run the complete train-only nested OOF evaluator. The evaluator receives only official labelled training rows, fold indices, and frozen parent predictions. It must return two sealed validation WMAPEs and fixed matched-parent controls. No test rows, test labels, official score, historical submission predictions, or future feedback may enter the reward.

Use a predeclared dual-target reward such as:

`R = 0.5 * (wmape_parent_iron - wmape_graph_iron) + 0.5 * (wmape_parent_time - wmape_graph_time)`

with hard penalties/rejection if either target is worse than its parent gate, nonfinite, clipped beyond the contract, or fails reproducibility. Record the two target gains separately; never let a large time gain hide an iron regression. A reward is valid only after the candidate's predictions are sealed and an independent scorer attaches the held labels. The policy sees the scalar reward and a reason code after scoring, never held labels or row-level residuals.

## GRPO implementation checks

1. **Group identity:** For every prompt/fold and every update, sample exactly `G >= 4` distinct graph episodes from the same frozen old policy. Save prompt id, graph token sequence, validity mask, graph hash, and group membership. If all graphs are identical, mark the group zero-information and skip the policy update.
2. **Actual rewards:** Every `r_i` must be produced by a completed nested evaluator run. No predicted reward, placeholder, copied score, or score from an unobserved branch may enter the group. Save the evaluator/source/data hashes and the sealed prediction hash with each reward.
3. **Zero variance:** Compute `mu=mean(r)` and `sigma=std(r, ddof=0)` within each actual group. If `sigma < 1e-8`, use zero advantages and do not update; do not divide by a fabricated epsilon and call it learning. Log `reward_count`, `reward_mean`, `reward_std`, and `zero_variance=true`.
4. **Advantage:** For an outcome reward, `A_i=(r_i-mu)/max(sigma, 1e-8)` is allowed only when sigma is nonzero. Broadcast the same detached scalar to valid action tokens; padding/STOP masks must receive no gradient. Do not use held-row residuals as token-level rewards.
5. **Old log probabilities:** At sampling time save the exact per-action `logp_old` under the old-policy parameters, including action masks and categorical logits before sampling. Never recompute old log probabilities from a later checkpoint or round. Check `isfinite(logp_old)` and store a policy state hash.
6. **Ratios and clipping:** In the update, compute `ratio=exp(logp_new-logp_old)` per valid token, with the saved mask. Use the same epsilon for positive and negative advantages and optimize `min(ratio*A, clip(ratio,1-eps,1+eps)*A)`. Report clip fraction and ratio quantiles. Abort on nonfinite ratios or a ratio range outside a fixed diagnostic bound.
7. **Reference/KL:** At each outer GRPO iteration freeze `pi_ref` as a byte/hash-identified copy of the policy before the iteration. Add the reference KL term to the loss, not to the group reward. For categorical actions use the full masked categorical KL where available; if using sampled-action estimator, record the exact estimator and prove nonnegativity/finite values. Never silently reset the reference per minibatch.
8. **Update cadence:** Save `pi_old`, sample all group episodes, score all of them, then perform the predeclared number `mu` of gradient updates. Do not sample a group with a partially updated policy. A new round must actually sample from the updated policy; merely replaying old graphs is not an iteration.
9. **Replay:** A replay buffer may store old episodes for diagnostics or a separately specified off-policy method, but this GRPO update must use fresh on-policy groups with matching old log probabilities. Never assign new rewards to old graphs without rerunning the frozen evaluator and recording the reason.
10. **Checkpoint/state:** Save policy, optimizer, scheduler (if any), RNG states for Python/NumPy/torch, action sampler state, graph grammar hash, and source/data hashes at every round. A resume must restore all of them and reproduce the next sampled group bitwise or report why exact replay is unavailable.
11. **Selection:** The policy may rank or prioritize branches for the next round, but a candidate becomes eligible only after an independent three-fold dual-target outer gate and clean-room reproduction. Policy reward, official score, and test predictions cannot choose an epoch, calibration, or deployment output.
12. **No reward hacking:** Reward code must be immutable during a round. A graph that fails compilation, positivity, worker/scorer isolation, or provenance receives a fixed invalid penalty and cannot be repaired by tuning until the next explicitly frozen proposal.

## CPU minimum implementation for a 19-hour window

Use a deterministic categorical policy with at most 6 action positions and a grammar of at most 8 actions per position. One round should run `B=4` prompts/fold capsules, `G=4` fresh graphs per prompt, and one complete nested evaluator per graph. Cache only train-only fold artifacts keyed by exact graph/source/data hashes; never cache a score for a different fold or parent. Run at most two policy updates per round, then force a fresh round using the updated policy. Stop early only on a predeclared criterion (all groups zero variance, repeated invalid graphs, or no valid dual-target pass after the fixed round budget), not because a convenient graph looks good on one fold.

The honest minimal implementation may use a lightweight softmax table or small CPU MLP as the policy; it does not need a language model. The useful part of GRPO here is group-relative on-policy exploration plus exact provenance, not the size of the policy network. If compute cannot evaluate the nested reward for a complete group, run no GRPO update and report insufficient evidence.

## Admission gate

Before running: test the evaluator on fixed graphs with known hashes; verify worker packets contain no outer-valid labels; verify scorer attaches labels only after predictions are sealed; run a ratio/KL unit test with a toy categorical policy; and perform one dry-run group with rewards logged independently. Do not generate a submission ZIP unless an independently audited graph passes all outer folds on both targets and reproduces from the saved state.

Reference: Shao et al., “DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models,” arXiv:2402.03300v3, Section 4.1.1 and Algorithm 1, https://arxiv.org/abs/2402.03300.
