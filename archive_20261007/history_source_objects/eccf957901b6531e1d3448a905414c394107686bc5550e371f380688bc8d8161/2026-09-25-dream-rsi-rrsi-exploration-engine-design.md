# Dream-RSI × RRSI Exploration Engine for AI-gt

Date: 2026-09-25  
Status: design specification — pending user review before implementation

## 1. Purpose

The existing competition workflow has already produced real official improvements from V16 through V18E, but later rounds increasingly resembled candidate-family search plus replay-assisted budget allocation rather than recursive improvement of the exploration policy itself.

The new subsystem moves the recursion up one level:

- **Dream-RSI layer:** exploration policy itself is explicit executable configuration/code, replayed against accumulated realized discovery trees, then revised and redeployed.
- **RRSI layer:** the edit space stays open, but the search trajectory is regularized with history, novelty/stall handling, critics, cost/noise floors and pruning.
- **Model executor:** trains/evaluates whatever concrete model or composition the current exploration policy requests.
- **Promotion layer:** remains separate and conservative; no offline replay or local CV result can change the official current-best pointer.

The goal is not to claim a byte-for-byte reproduction of the authors' systems. It is to build an auditable competition-specific implementation of their core mechanisms, while clearly recording every deviation.

## 2. Current factual anchor

Official incumbent:

- V18E_direction_1p5x
- score 96.4745
- Iron WMAPE 0.035140
- Time WMAPE 0.035371

Existing unscored fallback:

- V19B_time_alt_trajectory_probe

All new exploration trees branch from an explicit parent state, but policy edits are allowed to propose models that ignore the incumbent model structure and train from raw official training data.

## 3. Why the previous workflow is insufficient

Previous studies already had:

- multiple model families;
- parallel workers;
- historical replay of scheduling rules;
- RRSI-like leakage checks, duplicate suppression and promotion gates;
- conservative/aggressive/gating lanes.

However, the assistant still manually authored most search directions. Replay usually selected among fixed scheduling rules over a candidate pool that had already been designed by hand.

The missing recursive object is the **exploration policy** itself.

This subsystem therefore treats "what to explore next, how many branches, how much budget, how to stop, and when to switch islands" as the thing being evolved.

## 4. Architecture

### 4.1 Discovery tree store

Each realized online/local experiment becomes a node.

Required fields:

- node_id
- parent_node_ids
- round_id
- proposal_component
- hypothesis
- recipe fingerprint
- risk_lane
- model_family / representation_family
- target(s)
- data split provenance
- compute cost
- wall-clock cost
- evaluation metrics
- mean / tail / win-count diagnostics
- solver warnings
- accepted / rejected / unknown
- reason
- children
- launch-time observation set
- full artifact references

A tree contains only **realized** outcomes. Unknown proposals remain explicit unknowns and cannot be replayed as if their scores were known.

Multiple completed runs form a simulator pool.

### 4.2 Exploration-policy DSL

Policies are executable, serializable objects. The first implementation is a constrained DSL rather than unrestricted code mutation.

A policy contains:

1. **Island allocation**
   - conservative
   - aggressive
   - independent-origin
   - target-specific Time
   - target-specific Iron
   - symbolic/mechanism
   - representation
   - ensemble/portfolio
   - sample-level gating

2. **Parent selection**
   - incumbent-heavy
   - novelty-heavy
   - Pareto frontier
   - recent-yield
   - stalled-lineage revival
   - uniform / epsilon exploration
   - UCB-like allocation

3. **Proposal mutation budget**
   - number of component edits
   - allowed parameter radius
   - whether parent model structure may be discarded
   - whether signed combinations / extrapolation are permitted

4. **Parallelism**
   - number of concurrent islands
   - per-island worker quota
   - minimum reserved slots for high-risk and novelty lanes

5. **Stopping / pruning**
   - no-yield patience
   - cost-adjusted gain threshold
   - tail-risk threshold
   - novelty exhaustion
   - duplicate / near-duplicate cutoff

6. **Escalation rules**
   - when to open wider edit spaces
   - when to force untried components
   - when to move from single-child search to portfolio/gating
   - when to train from raw data instead of current champion ancestry

### 4.3 Replay simulator

Replay traverses only nodes already present in realized discovery trees.

A replayed policy may change:

- branch ordering;
- parent choices;
- concurrency grouping;
- stopping time;
- which realized child would have been expanded next;
- resource allocation.

It may **not** invent an outcome for an unexecuted node.

Policy replay score is multi-objective:

- best realized local gain found;
- area-under-best-so-far curve;
- cost to first useful discovery;
- tail risk / catastrophic branch rate;
- structural novelty reached;
- number of repeated/near-duplicate evaluations avoided.

The currently deployed policy is always included in the candidate-policy set.

### 4.4 Policy improver

The policy improver mutates the DSL itself.

Initial mutation operators:

- alter island budget shares;
- alter epsilon/UCB/novelty coefficients;
- alter minimum high-risk slots;
- alter edit-radius schedule;
- alter stall patience;
- enable/disable families;
- change parent-selection rule;
- change stopping criteria;
- change when portfolio/gating is activated;
- change when independent-origin training is forced.

Dreaming evaluates many policy revisions by replay across the **whole simulator pool**, not one lucky tree.

The winner becomes the next deployed exploration policy only if it beats or ties the incumbent policy under the replay objective and passes RRSI trajectory checks.

## 5. RRSI regularization layer

The competition-specific RRSI layer acts on the search trajectory, not on allowed model contents.

### 5.1 Edit history

Append-only JSONL history records:

- component(s) changed;
- hypothesis;
- edit count;
- parent policy;
- candidate policy;
- realized/replayed score;
- compute cost;
- verdict;
- accepted machinery;
- pruned machinery.

Previously falsified hypotheses are surfaced to the proposer so they are not blindly redrawn.

### 5.2 Annealed edit budget

Policy mutations receive a budget that changes with round and stall state.

- productive search: fewer simultaneous policy edits;
- stalled search: budget can expand, especially toward components never exercised by successful policies.

### 5.3 Critic

Pre-evaluation critic rejects or flags:

- leakage from validation/test/leaderboard labels;
- use of globally fitted OOF artifacts inside an outer holdout;
- metric-specific hard coding tied to one split;
- duplicate recipes with cosmetic metadata changes;
- impossible or non-reproducible recipes;
- proposals whose claimed novelty is false.

The critic must not reject a candidate merely because it is far from the incumbent prediction vector.

### 5.4 Noise / practical floor

Small local differences are recorded but separated from promotion evidence.

The floor is used to decide resource allocation, not to suppress exploration. A high-risk lane may continue below the floor if it is structurally novel and has reserved budget.

### 5.5 Cost rule

Each proposal records compute/time cost. Expensive branches are not banned, but replay score discounts branches that consume much more budget without reaching new frontier nodes.

### 5.6 Pruner

Components can be marked for pruning when:

- repeatedly tested without useful descendants;
- dominated by cheaper equivalent mechanisms;
- duplicated by another component family;
- structurally exhausted.

Pruning is reversible under explicit stall-revival policy.

## 6. Search islands for this competition

At least these islands must exist from day one:

### A. Conservative exploitation

- small blends;
- low-variance models;
- incumbent-preserving;
- purpose: reliable fallback.

### B. Aggressive extrapolation

- signed combinations;
- full component replacement;
- large blend ranges;
- deeper / higher-capacity models;
- purpose: seek jumps, accept more failed folds.

### C. Independent-origin models

- trained from raw data;
- no incumbent prediction as training target;
- new kernels, neural structures, projections, mixture models.

### D. Time-specific attack

Time has been unchanged online since V16; this island receives protected budget until it either finds a robust branch or is explicitly pruned.

### E. Iron-specific orthogonal attack

Seek new residual directions rather than scaling the V17→V18D direction.

### F. Mechanism / symbolic search

- learned expressions;
- target decompositions;
- interaction discovery;
- protected division / nonlinear grammar.

### G. Portfolio / gating

Allows weak or individually losing experts to combine if nested OOF evidence supports complementary residuals.

## 7. Evaluation protocol

Three levels are kept separate.

### Level 1 — cheap screen

- two-fold or similarly cheap paired evaluation;
- used only for budget allocation.

### Level 2 — critic

- historical five-fold / nested OOF;
- all trainable meta-combination weights learned strictly inside outer training rows.

### Level 3 — frozen fresh partitions

- candidate/policy recipe frozen before opening;
- no post-hoc weight changes;
- reused historical rows are explicitly acknowledged as not independent external data.

Leaderboard feedback is recorded as realized online evidence after submission, never inferred before submission.

The previous historical-score RBF trajectory proxy is not a hard gate. A positive weighted average of past scores cannot extrapolate above the historical maximum, so it is unsuitable as a record-prediction criterion.

## 8. Dreaming cycle

One outer cycle:

1. Deploy exploration policy π_t.
2. Execute its selected real experiments.
3. Append complete realized discovery tree T_t.
4. Add T_t to simulator pool H_t.
5. Generate policy revisions π_t^1 ... π_t^M.
6. Replay all candidate policies across H_t.
7. Apply RRSI history/critic/cost/pruning checks.
8. Select best policy with π_t itself included.
9. Deploy selected policy for the next real round.

The process improves **search behavior**, while concrete model winners are still evaluated independently.

## 9. Initial bootstrap from existing history

Existing reports and evidence become bootstrap realized trees, including:

- Dream-RSI greedy audit;
- mechanism/grammar replay;
- V16→V18E official successful lineage;
- V18A failed online probe;
- V19A/V19B development;
- heterogeneous-risk study;
- independent-origin study.

Where exact launch ordering or parent metadata is unavailable, nodes are marked historical_partial and replay capabilities are restricted rather than fabricated.

## 10. Tests required before first deployment

Tests must be written before implementation for:

1. replay never reads unexecuted-node outcomes;
2. launch-time history contains no future completions;
3. policy incumbent is always a replay candidate;
4. policy replay is deterministic with fixed seed;
5. edit-budget enforcement;
6. reserved novelty/high-risk slots;
7. stall redirection to untried components;
8. duplicate recipe rejection;
9. outer/inner row isolation metadata;
10. critic does not reject merely for distance from incumbent;
11. pruned component is excluded unless revival is explicit;
12. replay score charges all realized nodes traversed;
13. simulator-pool evaluation aggregates across multiple trees;
14. accepted policy and full edit history serialize/reload exactly.

## 11. First implementation milestone

Milestone 1 deliberately does **not** train a new competition model.

It delivers:

- discovery-tree schema;
- importers for existing historical studies;
- exploration-policy DSL;
- replay engine;
- RRSI-style history / edit-budget / stall / novelty / critic / pruner;
- policy mutation generator;
- replay comparison report for at least the existing historical tree pool;
- unit tests.

Only after that report exists do we deploy the first policy-improved real search round.

## 12. Success criteria

Architecture success is not "score immediately increases."

Milestone 1 succeeds if:

- all realized/unknown history is represented without fabrication;
- policy revisions can be replayed over multiple historical trees;
- a policy can change branch order, parallel allocation and stopping behavior;
- RRSI regularization is auditable;
- the current deployed policy is never silently removed from comparison;
- all tests pass;
- replay output states exactly what it can and cannot infer.

Competition success remains separate: a new numbered version only exists after a real submission exceeds the current official best.
