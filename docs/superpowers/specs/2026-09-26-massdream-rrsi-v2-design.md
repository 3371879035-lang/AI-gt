# MassDream-RSI × RRSI v2 for AI-gt

Date: 2026-09-26  
Status: approved design — awaiting written-spec review before implementation planning

## 1. Purpose

AI-gt has reached an exploitation bottleneck. The current official best is V20Y = 96.4786, but V20Y is not a new architecture: it keeps V18E Time and extrapolates the V18E→V19A Iron direction. Earlier large jumps came from structural changes such as joint latent targets, new finite-basis families, pressure decomposition, cross-target propagation, bagged joint latent models, and cross-lineage composition.

The next subsystem therefore moves recursive improvement one level higher:

- **MassDream layer:** the object being evolved is a research program, not merely epsilon/UCB/budget parameters.
- **RRSI layer:** the edit space stays open, but proposal history, leakage checks, duplicate detection, stall redirection, cost accounting and noise-aware selection regularize how search moves.
- **Parallel real-search layer:** multiple research islands execute simultaneously on CPU, subject to worker limits.
- **Promotion layer:** remains independent; local replay/CV cannot replace the official champion pointer.

The immediate goal is not to claim that Dream-RSI or RRSI already improve competition score. The goal is to make them testable: compare their search process against simpler fixed/round-robin exploration under matched real-training budgets.

## 2. Historical diagnosis

### 2.1 Too much scheduling Dream, too little research-program Dream

The M1 engine and later rounds replayed hundreds of policy candidates, but most policy variation affected scheduling quantities such as epsilon, UCB, novelty weighting, budget shares, stopping and family enablement. Concrete model structures were still mostly authored manually.

That means the system often did:

```
assistant defines candidate families
        ↓
Dream/RRSI reallocates budget
        ↓
trainer executes candidates
```

rather than:

```
history
  ↓
agent proposes alternative research programs
  ↓
mass replay / regularization
  ↓
selected policies generate genuinely new real experiments
```

### 2.2 Replay worlds are sparse and highly dependent

The first M1 import contained many records but only a small subset was causally replayable, with effectively one independent evidence group. Later folds and seeds expand observations but do not create independent worlds automatically.

Therefore replay score must explicitly track evidence-group diversity and must not treat folds from one study as independent external confirmation.

### 2.3 The reward collapsed useful specialists

A single scalar reward can discard useful target-specific experts. V20X/V20Y demonstrate this directly:

- V20X Iron improved while Time worsened.
- V20Y kept the same improved Iron and restored the previous Time, producing the new official best.

Future replay therefore retains target-level and lineage-level outcome vectors instead of reducing every node immediately to one scalar.

### 2.4 Current-node performance was overweighted

Some historical branches improved only after deeper descendants. Early pruning based mainly on root-node gain conflicts with the requirement to preserve depth. The next engine scores both present performance and descendant productivity.

### 2.5 Exploitation is still useful but is no longer the only research program

V20Y proves that known directions can still yield real gains. The system therefore does not abandon exploitation. Instead, exploitation becomes one protected island among several, while structural-origin, target-representation, history-training, revival and cross-lineage islands receive their own reserved budgets.

## 3. Design principles

1. **Open research space, regularized trajectory.** RRSI constraints govern how search moves, not which model family is legal.
2. **Unknown stays unknown.** Replay never fabricates outcomes for unexecuted experiments.
3. **Target-level evidence is first-class.** Iron, Time and combined score remain separate until a decision rule explicitly combines them.
4. **Depth protection is explicit.** A structurally novel lineage can receive child and grandchild budget even when the root loses.
5. **Parallelism is logical and physical.** Multiple islands progress concurrently; real CPU workers are capped by available resources.
6. **Search methods are themselves benchmarked.** MassDream/RRSI must beat or justify itself against fixed and round-robin policies under matched real-training budgets.
7. **Official feedback is version-level evidence only.** Leaderboard totals and target WMAPEs never become per-sample hidden labels.
8. **Reproducibility is mandatory.** Every real experiment has a recipe fingerprint, source snapshot, seed, cost, provenance and output artifact.

## 4. Research-program policy

The v2 policy is an executable, serializable research program composed of typed operations.

### 4.1 Core operations

- `NEW_ORIGIN(family, representation, target_scheme)`
- `DEEPEN(lineage, depth_budget)`
- `REVIVE(lineage, reason)`
- `HYBRIDIZE(parent_a, parent_b, mechanism)`
- `ROTATE_TARGET(target_scheme)`
- `CHANGE_REPRESENTATION(representation)`
- `SWITCH_INDUCTIVE_BIAS(family)`
- `DISTILL_HISTORY(teacher_set, student_family, objective)`
- `RESIDUAL_ATTACK(target, reference)`
- `TARGET_SPECIALIZE(target)`
- `BUILD_PORTFOLIO(member_set, constraint)`
- `FIT_GATING(member_set, gating_family)`
- `ALLOCATE_DEPTH(fraction)`
- `ALLOCATE_BREADTH(fraction)`
- `PRUNE(lineage, evidence)`
- `STOP(condition)`

A later milestone may add unrestricted `GENERATE_NEW_PROGRAM`, but v2 starts with typed operations so leakage, provenance and reproducibility can be audited.

### 4.2 Policy population

MassDream does not collapse immediately to one strategy. It maintains a population containing at least:

- exploitation-heavy;
- breadth-heavy;
- depth-heavy;
- revival-heavy;
- fresh-origin;
- history-distillation;
- cross-lineage hybridization;
- target-specialist.

The incumbent policy is always included in replay comparisons.

## 5. Mass dreaming

### 5.1 Candidate count

Initial dream batch: **4096 research policies**.

If replay runtime remains cheap and deterministic, later rounds may expand to **8192–16384** without increasing real model-training budget.

The dream count is not a success metric by itself. The value comes from producing meaningfully different executable research programs.

### 5.2 Replay limits

Replay may alter:

- experiment order;
- parent/lineage choice;
- which realized descendant receives expansion;
- island budget;
- depth/breadth balance;
- concurrency grouping;
- stopping and revival decisions.

Replay may not:

- infer results for unexecuted proposals;
- use final outcomes before their historical completion time;
- treat one fold as an independent world when it shares the same study;
- convert leaderboard summary scores into hidden sample labels.

## 6. Outcome vector and policy selection

Each realized experiment exposes a vector:

```
[
  delta_iron,
  delta_time,
  delta_score,
  local_stability,
  cost,
  wall_time,
  structural_novelty,
  lineage_depth,
  descendant_productivity,
  reproducibility_status
]
```

### 6.1 Specialist preservation

An experiment with strong Iron gain and weak Time loss is preserved as an Iron specialist rather than discarded solely because combined score is negative.

Likewise for Time.

### 6.2 Descendant productivity

For lineage L, maintain descriptive quantities such as:

- current node gain;
- best descendant gain;
- improvement slope across depth;
- number of useful descendants;
- structural novelty reached;
- cost per useful descendant.

These signals influence exploration budget. They do not replace final model validation.

### 6.3 Multi-objective selection

Policy selection uses Pareto filtering followed by a deterministic tie-breaker over:

1. best validated target-specific or combined improvement reached;
2. area under best-so-far curve;
3. cost to first useful discovery;
4. structural coverage;
5. descendant productivity;
6. catastrophic branch rate;
7. duplicate/wasted-work rate.

No single historical scalar reward is allowed to veto target-specific potential.

## 7. Parallel real-search islands

All six islands exist simultaneously. Logical islands can exceed physical CPU workers; a scheduler maps them to available workers.

### A. V20Y exploitation

Purpose: retain proven gains and continue low-cost searches around verified target specialists.

Restrictions: exploitation may not consume all workers while other protected islands have runnable work.

### B. Time reboot

Purpose: attack the Time plateau from a new root.

Rules:
- do not continue the failed V19B amplification path by default;
- prefer new target decompositions, representations and learners;
- preserve Time-only experts independently from Iron.

### C. Fresh-origin models

Purpose: create truly independent prediction directions.

Rules:
- training target cannot be champion predictions;
- champion may be used only later for residual comparison or validated ensemble construction;
- include non-tree and neural/table-attention/retrieval families that are CPU-feasible.

### D. Target / representation discovery

Purpose: change the problem representation itself.

Examples:
- rate / ratio / latent targets;
- nonlinear shared Iron-Time state;
- supervised projections;
- conditional target systems;
- learned feature-token interactions.

### E. History-as-training-data

Purpose: use V2→V20 models and predictions as teachers or meta-signals without pretending they are new ground-truth labels.

Allowed uses:
- fold-local teacher distillation;
- teacher disagreement features;
- residual/advantage prediction;
- lineage-conditioned student training;
- teacher subset selection.

All outer-holdout teacher signals must be generated without outer-holdout labels.

### F. Revival / deep lineage

Purpose: protect structurally novel branches from shallow pruning.

Minimum protected depth can be root→child→grandchild unless:
- leakage is detected;
- configuration is invalid or inert;
- the same hypothesis has already been falsified under equivalent conditions;
- execution becomes infeasible.

## 8. RRSI v2 regularization

RRSI is not a conservative lane. It is a trajectory regularizer.

### 8.1 Hard rejection

Reject only for:
- data leakage;
- invalid provenance;
- duplicate/effectively identical recipe;
- irreproducible or malformed execution;
- known inert configuration edits;
- forbidden hidden-label use.

### 8.2 Soft resource reduction

Low gain alone does not prune. Reduced budget requires a combination of:
- weak current gain;
- weak descendant productivity;
- low novelty;
- sufficient depth already explored;
- no important untried child operations.

### 8.3 Stall handling

When a policy population stalls, reserved slots are redirected toward:
- families never exercised;
- target transformations never exercised;
- revival candidates;
- cross-lineage combinations not yet tested;
- fresh-origin models.

### 8.4 Edit history

Every edit records:
- component;
- hypothesis;
- parent;
- operation sequence;
- evidence available at proposal time;
- real/replayed outcome;
- cost;
- accepted/rejected/unknown;
- rejection reason;
- descendants later produced.

Falsified hypotheses are available to the proposer so cosmetic variants are not redrawn.

## 9. Model-proposer autonomy

The proposer receives:

- current discovery graph summary;
- accepted and falsified hypotheses;
- underexplored operation types;
- lineage productivity statistics;
- target-specific frontier;
- current real-compute budget.

It does **not** receive a hand-authored instruction such as “try GP next” or “Time is the priority” unless that is itself the output of a prior policy.

The proposer emits typed research programs. The critic validates them. The executor converts valid programs into concrete model-training jobs.

This is the main difference from M1.

## 10. CPU execution policy

For the current phase:

- GPU = disabled.
- Real model training uses at most the measured safe number of CPU worker processes; initial default cap is 4.
- Dream replay may run at higher logical concurrency because it does not retrain models.
- Numerical libraries receive explicit thread limits where supported.
- Any route that becomes compute-bound is recorded as such rather than silently truncated.

A later GPU milestone is triggered by measured throughput bottlenecks in neural/multi-seed/distillation/nested-validation work, not by model name alone.

## 11. Evaluation protocol

### Level 0 — liveness

Verify recipe validity, feature/target provenance, no leakage, deterministic configuration, expected output shape.

### Level 1 — cheap screen

Use low-cost folds only to allocate initial budget. Negative Level-1 performance does not automatically terminate a protected deep lineage.

### Level 2 — lineage continuation

Execute protected child/grandchild experiments and update descendant productivity.

### Level 3 — strict nested confirmation

For promising concrete candidates or learned ensembles:
- all trainable meta-weights learned inside outer training rows;
- all teacher/OOF signals fold-local;
- frozen recipe before final confirmation partitions are opened.

### Level 4 — official submission

Only after a concrete submission is chosen. Official feedback is appended to the discovery graph after the result is observed.

## 12. Search-policy benchmark

Every major real-search round reserves matched budgets for three controllers:

1. **MassDream-RSI × RRSI v2**
2. **Fixed policy** — frozen hand-written parallel search
3. **Round-robin baseline** — equal or predetermined family allocation

Comparison metrics:
- best local validated gain reached;
- useful discoveries per real fit;
- cost/time to first frontier improvement;
- structural coverage;
- number of duplicate/inert fits;
- quality of descendants produced.

No claim that Dream-RSI/RRSI improves search efficiency is allowed until this comparison exists.

## 13. Historical bootstrap

Import V2→V20 with explicit status.

At minimum preserve:
- official successes;
- official failures;
- withdrawn/unsubmitted proposals;
- unscored retained candidates;
- local-only experiments;
- parent/child links where documented;
- exact prediction deltas where available;
- cost/runtime where available;
- whether history is causal-replayable or descriptive-only.

Do not fabricate missing parent edges or launch times.

V20Y becomes the current official anchor, but it is represented as exploitation of an existing Iron direction, not as a structural breakthrough.

## 14. Reproducibility and audit

Each real job produces:
- recipe JSON;
- fingerprint;
- parent lineage IDs;
- code snapshot/commit;
- data hashes;
- train/validation row IDs;
- seeds;
- worker/thread configuration;
- start/completion time;
- warnings;
- prediction artifact;
- validation metrics;
- cost record.

The MassDream policy and complete edit history are serializable and deterministic under a fixed random seed.

No experiment may overwrite a frozen official version.

## 15. Tests required before first deployment

At minimum:

1. unknown outcomes cannot enter replay;
2. future completions cannot enter launch observations;
3. incumbent policy remains a candidate;
4. mass replay is deterministic for a fixed seed;
5. 4096-policy generation contains more than cosmetic duplicates;
6. vector reward preserves target specialists;
7. Pareto filtering keeps Iron-only and Time-only improvements when appropriate;
8. descendant productivity can protect a weak root;
9. low current gain alone cannot prune a protected lineage;
10. explicit hard-rejection conditions do prune;
11. stall redirects budget to untried operation types;
12. history-teacher signals are outer-fold safe;
13. teacher predictions are not treated as independent labels;
14. real worker cap is enforced;
15. logical islands can progress with fewer physical workers;
16. duplicate/inert recipes are rejected;
17. partial history cannot be causal replayed beyond recorded evidence;
18. leaderboard results enter only after observation;
19. fixed and round-robin controller baselines receive matched real-fit budgets;
20. complete policy/edit history round-trips exactly.

## 16. First implementation sequence

Milestone A — **history diagnosis and graph rebuild**
- consolidate V2→V20 and M1/local experiments;
- distinguish causal replay, descriptive history and unknowns;
- compute target/frontier/lineage summaries.

Milestone B — **MassDream policy language**
- implement typed research-program operations;
- policy population;
- 4096-policy generator;
- vector replay objective;
- descendant-productivity signals.

Milestone C — **RRSI v2**
- open-space proposer interface;
- hard critic;
- duplicate/inert detection;
- stall redirection;
- depth-protection rules.

Milestone D — **parallel CPU executor**
- six logical islands;
- max-4 physical training workers;
- fold-safe teacher/distillation interface;
- lineage continuation.

Milestone E — **controller benchmark**
- MassDream vs fixed vs round-robin under matched real-fit budgets.

Milestone F — **first recursive round**
- dream thousands of research policies;
- select a diverse policy population;
- execute multiple islands concurrently;
- append new realized nodes;
- dream again.

Milestones B/C/D can be implemented in parallel after Milestone A defines the shared schema. Real experimental islands can run concurrently once the executor and provenance checks are green.

## 17. Success criteria

### Architecture success
- the proposer, not the assistant, generates the concrete research-program population;
- at least 4096 non-cosmetic policies are replayed;
- six logical islands receive executable proposals;
- weak-but-productive lineages can survive;
- specialist target gains are preserved;
- all safety/provenance tests pass;
- matched-budget controller baselines exist.

### Search success
- MassDream/RRSI finds useful validated descendants with better real-fit efficiency or better frontier quality than both controller baselines.

### Competition success
- remains separate: only an actually scored submission above the current official best changes CURRENT_BEST.json.

## 18. Explicit non-claims

This subsystem does not claim:
- to reproduce Dream-RSI or RRSI byte-for-byte;
- that more dreaming guarantees a better competition model;
- that replay predicts unseen model-family outcomes;
- that historical folds are independent worlds;
- that V20Y proves larger extrapolation coefficients will improve;
- that teacher predictions are new labels;
- that CPU is permanently sufficient;
- that a structural breakthrough has already been found.

## 19. External method anchors

- Dream-RSI project: https://dream-rsi.com/
- RRSI repository: https://github.com/google-research/rrsi
- Huxley-Gödel Machine paper: https://arxiv.org/abs/2510.21614

These sources motivate the meta-exploration, open-edit-space regularization and lineage-productivity concepts. Competition-specific operations, reward vectors, islands and promotion rules are AI-gt engineering adaptations.
