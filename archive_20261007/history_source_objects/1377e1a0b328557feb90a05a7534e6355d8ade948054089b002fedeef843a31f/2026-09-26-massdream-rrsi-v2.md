# MassDream-RSI × RRSI v2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a CPU-first recursive research engine that imports V2→V20 history, generates and replays thousands of typed research programs, regularizes search with RRSI v2, executes six logical research islands under a four-worker CPU cap, and benchmarks MassDream against matched-budget fixed and round-robin controllers.

**Architecture:** A self-contained package under `work/massdream_rrsi_v2_20260926/` owns immutable history, research-program policies, vector replay, lineage productivity, RRSI trajectory rules, proposer/executor adapters and controller benchmarking. Milestone A establishes the shared schema/history graph; after that, policy generation/replay, RRSI, and executor work can proceed independently and are integrated only once their contracts pass. The official champion pointer remains read-only during research.

**Tech Stack:** Python 3.13+, standard library dataclasses/json/pathlib/hashlib/random/concurrent.futures, NumPy/Pandas/scikit-learn/joblib for research adapters, pytest. CPU only for v2; no new GPU dependency.

**Spec:** `docs/superpowers/specs/2026-09-26-massdream-rrsi-v2-design.md`

## Global Constraints

- Initial mass-dream batch is exactly **4096** research policies; later batches may be 8192–16384 only after deterministic/runtime checks.
- Six logical islands always exist: V20Y exploitation, Time reboot, fresh-origin, target/representation, history-as-training-data, revival/deep-lineage.
- Real model training is CPU-only with an initial physical worker cap of **4**.
- Replay never fabricates unexecuted outcomes and never observes results before historical completion.
- Outcome state preserves `delta_iron`, `delta_time`, `delta_score`, stability, cost, novelty, lineage depth, descendant productivity and reproducibility separately.
- Low current gain alone cannot prune a protected novel lineage.
- Hard rejection is limited to leakage, invalid provenance, duplicate/inert recipes, malformed/non-reproducible execution, forbidden hidden-label use or equivalent already-falsified edits.
- V2→V20 teacher predictions are meta/teacher signals, never independent ground-truth labels.
- Official leaderboard feedback is appended only after it is observed and is never converted into per-sample hidden labels.
- `CURRENT_BEST.json` is read-only for this implementation; no local result may promote a champion.
- Frozen historical versions are never overwritten.
- Search-efficiency claims require matched real-fit budgets against both fixed and round-robin controllers.
- Every real job records code/data hashes, exact row membership, seeds, runtime/cost, warnings, predictions and lineage metadata.

## Review Focus

1. **History leakage:** a replay launch must not see a node completed later; Task 2 owns explicit time-order tests.
2. **Policy collapse:** 4096 generated policies must be structurally non-cosmetic rather than seed/name variants; Task 4 owns equivalence-class coverage tests.
3. **Specialist loss:** Iron-only or Time-only progress must survive vector/Pareto selection; Task 3 owns specialist-preservation tests.
4. **Teacher leakage:** history-distillation adapters must generate outer-fold teacher signals without outer-fold labels; Task 7 owns row-provenance tests.
5. **Budget mismatch:** controller benchmark must count the same real-fit budget and cannot count replay evaluations as free extra model fits; Task 9 owns matched-budget assertions.

---

### Task 1: Package bootstrap and immutable shared schema

**Files:**
- Create: `work/massdream_rrsi_v2_20260926/massdream/__init__.py`
- Create: `work/massdream_rrsi_v2_20260926/massdream/schema.py`
- Create: `work/massdream_rrsi_v2_20260926/massdream/fingerprint.py`
- Create: `work/massdream_rrsi_v2_20260926/tests/test_schema.py`
- Create: `work/massdream_rrsi_v2_20260926/requirements.txt`
- Create: `work/massdream_rrsi_v2_20260926/pytest.ini`

**Interfaces:**
- Produces `OutcomeVector`, `ExperimentNode`, `LineageStats`, `ResearchOp`, `ResearchProgram`, `PolicyPopulation`, `ControllerBudget`, `recipe_fingerprint(recipe) -> str`.
- All later tasks import these exact objects.

- [ ] **Step 1: Write failing schema/fingerprint tests**
  - `test_nodes_are_frozen`
  - `test_outcome_vector_preserves_targets_separately`
  - `test_cosmetic_metadata_does_not_change_recipe_fingerprint`
  - `test_structural_operation_change_does_change_fingerprint`
  - `test_research_program_json_round_trip_is_exact`

- [ ] **Step 2: Run red tests**

Run:
```bash
cd work/massdream_rrsi_v2_20260926
pytest -q tests/test_schema.py
```
Expected: import failures because package objects do not yet exist.

- [ ] **Step 3: Implement the minimal immutable dataclasses and canonical hashing**
  - `OutcomeVector(delta_iron: float|None, delta_time: float|None, delta_score: float|None, stability: float|None, cost: float, wall_time: float, novelty: float, lineage_depth: int, descendant_productivity: float|None, reproducible: bool)`
  - `ExperimentNode(..., status: Literal["completed","unknown","withdrawn","rejected"], outcome: OutcomeVector|None, evidence_group: str, historical_partial: bool)`
  - `ResearchOp(kind: str, params: Mapping[str, JSONValue])`
  - `ResearchProgram(program_id: str, operations: tuple[ResearchOp,...], island: str, seed: int)`
  - Fingerprint ignores only cosmetic fields `display_name,note,created_at,parent_label`.

- [ ] **Step 4: Run green tests**

Expected: all Task-1 tests pass.

- [ ] **Step 5: Commit**

```bash
git add work/massdream_rrsi_v2_20260926
git commit -m "feat: add MassDream v2 shared schemas"
```

### Task 2: V2→V20 history graph and evidence provenance

**Files:**
- Create: `massdream/history.py`
- Create: `massdream/importers.py`
- Create: `massdream/history_audit.py`
- Create: `tests/test_history.py`
- Create: `config/history_sources.json`

**Interfaces:**
- Consumes Task-1 schema/fingerprints.
- Produces `HistoryGraph`, `HistoryView`, `import_repository_history(repo_root: Path) -> HistoryGraph`, `audit_history(graph) -> HistoryAudit`.
- `HistoryGraph.observable(node_id, launch_time)` returns only information available at that launch.

- [ ] **Step 1: Write failing history tests**
  - V20Y is imported as current official anchor but marked `structural_breakthrough=False`.
  - V20X is a scored failure with the same Iron specialist signal and worse Time.
  - V18F is withdrawn/unsubmitted, not a realized failure.
  - V19B remains unscored/unknown.
  - a launch cannot observe a later completion.
  - `historical_partial=True` prevents unsupported causal traversal.
  - folds sharing one study/evidence group are not counted as independent worlds.

- [ ] **Step 2: Run red tests**

- [ ] **Step 3: Implement repository/file importers**
  - Consume `SUBMISSION_LEDGER.csv`, `CURRENT_BEST.json`, V20Y receipt, existing historical reports and any materialized M1 evidence.
  - Never infer missing parents/timestamps; encode them as partial.
  - Keep exact prediction deltas when available as artifact references, not embedded hidden labels.

- [ ] **Step 4: Run audit and tests**

Run:
```bash
pytest -q tests/test_history.py
python -m massdream.history_audit --repo-root ../..
```
Expected: zero provenance/time-order violations.

- [ ] **Step 5: Commit**

### Task 3: Vector frontier and lineage-productivity engine

**Files:**
- Create: `massdream/frontier.py`
- Create: `massdream/productivity.py`
- Create: `tests/test_frontier.py`

**Interfaces:**
- Produces `pareto_frontier(nodes) -> tuple[str,...]`, `specialist_frontiers(graph) -> dict[str,tuple[str,...]]`, `lineage_stats(graph, lineage_id) -> LineageStats`, `should_protect_depth(stats, novelty, depth) -> bool`.

- [ ] **Step 1: Write failing tests**
  - Iron-only gain survives despite negative combined score.
  - Time-only gain survives analogously.
  - V20X Iron component is visible as a specialist while V20X whole submission is not promoted.
  - weak root followed by improving descendants gets protected.
  - flat weak descendants eventually lose depth protection.
  - current gain alone cannot force pruning while protected depth remains.

- [ ] **Step 2: Verify red**

- [ ] **Step 3: Implement Pareto and descriptive descendant-productivity calculations**
  - Do not invent statistical confidence.
  - Tie-break deterministic by fingerprint/program id.

- [ ] **Step 4: Verify green and commit**

### Task 4: Typed research-program DSL and 4096-policy MassDream generator

**Files:**
- Create: `massdream/ops.py`
- Create: `massdream/generator.py`
- Create: `massdream/population.py`
- Create: `tests/test_generator.py`
- Create: `config/operations.json`

**Interfaces:**
- `generate_programs(graph, population, n=4096, seed=260926) -> tuple[ResearchProgram,...]`
- `cluster_population(programs) -> PolicyPopulation`
- Supported operations exactly match spec section 4.1.

- [ ] **Step 1: Write failing generator tests**
  - exactly 4096 programs generated with fixed seed;
  - deterministic byte-equivalent serialization across two processes;
  - >90% unique structural fingerprints;
  - all eight policy archetypes represented;
  - all six real-search islands represented;
  - program mutation changes research operations, not only numeric scheduler fields;
  - a stall state increases untried operation/family representation.

- [ ] **Step 2: Verify red**

- [ ] **Step 3: Implement seeded typed-program generation**
  - Mutate operation sequences and parameters from history/frontier/productivity summaries.
  - Keep a configurable incumbent program in every population.
  - No model outcomes are predicted here.

- [ ] **Step 4: Verify 4096 generation runtime and determinism**

- [ ] **Step 5: Commit**

### Task 5: Mass replay simulator and multi-objective policy ranking

**Files:**
- Create: `massdream/replay.py`
- Create: `massdream/objective.py`
- Create: `tests/test_replay.py`

**Interfaces:**
- `replay(program: ResearchProgram, graph: HistoryGraph, budget: ControllerBudget) -> ReplayResult`
- `rank_programs(results, incumbent_id) -> tuple[ReplayResult,...]`

- [ ] **Step 1: Write failing replay tests**
  - unknown node outcomes never enter replay;
  - future completion never enters launch observations;
  - replay charges every realized node traversed;
  - target specialists remain visible;
  - no scalar reward can erase target-level frontier state;
  - incumbent policy is always ranked alongside candidates;
  - same seed/history gives byte-identical report;
  - partial history restricts traversal rather than fabricating edges.

- [ ] **Step 2: Verify red**

- [ ] **Step 3: Implement vector replay and deterministic Pareto/tie-break ranking**

- [ ] **Step 4: Run green tests and a 4096-program dry replay**

Expected: no model training and no official pointer writes.

- [ ] **Step 5: Commit**

### Task 6: RRSI v2 trajectory regularization

**Files:**
- Create: `massdream/rrsi.py`
- Create: `massdream/critic.py`
- Create: `massdream/edit_history.py`
- Create: `tests/test_rrsi.py`

**Interfaces:**
- `screen(program, context) -> CriticVerdict`
- `edit_budget(round_index, stalled) -> int`
- `exploration_directive(history, graph) -> ExplorationDirective`
- `prune_decision(lineage_stats, evidence) -> PruneDecision`

- [ ] **Step 1: Write failing RRSI tests**
  - leakage/invalid provenance/duplicates/inert edits hard-reject;
  - distance from champion alone never rejects;
  - low gain alone never hard-rejects;
  - protected shallow lineage is not pruned;
  - repeated falsified equivalent hypothesis is rejected;
  - stall reserves slots for untried operations/families;
  - accepted edit history round-trips exactly.

- [ ] **Step 2: Verify red**

- [ ] **Step 3: Implement hard critic, soft resource rules and append-only edit history**

- [ ] **Step 4: Verify green and commit**

> After Task 2 is green, Tasks 3–6 are independent enough to implement in parallel branches/worktrees and merge through their declared interfaces.

### Task 7: Fold-safe model proposer adapters and history-as-training-data interface

**Files:**
- Create: `massdream/proposer.py`
- Create: `massdream/teachers.py`
- Create: `massdream/recipes.py`
- Create: `tests/test_proposer.py`

**Interfaces:**
- `propose_jobs(program, graph, data_context) -> tuple[ExperimentJob,...]`
- `build_teacher_features(train_rows, outer_holdout_rows, teacher_specs) -> TeacherBundle`
- `ExperimentJob` carries recipe, exact row IDs, seeds, source code reference, island, lineage and expected outputs.

- [ ] **Step 1: Write failing proposer/teacher tests**
  - proposer receives history/frontier/productivity summaries but no hand-authored “try family X next” field;
  - outer-holdout labels are never consumed by teacher generation;
  - teacher predictions are metadata/features, not duplicated labels;
  - fresh-origin jobs cannot train on champion prediction as target;
  - history-distillation jobs record exact teacher lineage and fold provenance;
  - identical effective recipes collapse to one job.

- [ ] **Step 2: Verify red**

- [ ] **Step 3: Implement typed program→job translation and fold-local teacher adapter**

- [ ] **Step 4: Verify green and commit**

### Task 8: Parallel CPU executor and six-island scheduler

**Files:**
- Create: `massdream/executor.py`
- Create: `massdream/islands.py`
- Create: `massdream/artifacts.py`
- Create: `tests/test_executor.py`
- Create: `config/cpu.json`

**Interfaces:**
- `execute_jobs(jobs, max_workers=4) -> tuple[ExperimentResult,...]`
- `schedule_islands(program_population, runnable_jobs) -> Schedule`
- `append_realized(graph, result) -> HistoryGraph`

- [ ] **Step 1: Write failing executor tests**
  - max four physical training workers active;
  - all six logical islands can make progress with fewer workers;
  - exploitation cannot monopolize workers while protected islands have runnable work;
  - failed job records status/warnings without corrupting graph;
  - artifact writes are atomic and never overwrite frozen versions;
  - data/code hash mismatch aborts the job;
  - CPU thread limits are recorded.

- [ ] **Step 2: Verify red**

- [ ] **Step 3: Implement scheduler/executor/artifact writer**
  - Use `ProcessPoolExecutor(max_workers=4)` for real fits.
  - Isolate job directories under `runs/<round>/<job_id>/`.

- [ ] **Step 4: Verify with deterministic fake jobs, then one small real liveness job per enabled adapter**

- [ ] **Step 5: Commit**

> Tasks 7 and 8 can proceed in parallel once Task 1 schema is stable; integration waits for both to pass.

### Task 9: Matched-budget controller benchmark

**Files:**
- Create: `massdream/controllers.py`
- Create: `massdream/benchmark.py`
- Create: `tests/test_benchmark.py`

**Interfaces:**
- Controllers: `MassDreamController`, `FixedController`, `RoundRobinController`.
- `run_controller_benchmark(graph, budget, seed) -> ControllerBenchmark`.

- [ ] **Step 1: Write failing benchmark tests**
  - all controllers receive identical real-fit budget;
  - replay evaluations do not count as real model fits;
  - fixed controller recipe is frozen;
  - round-robin allocation is deterministic;
  - reports include best validated gain, useful discoveries/fit, time/cost to first frontier gain, structural coverage, duplicate/inert fit count.

- [ ] **Step 2: Verify red**

- [ ] **Step 3: Implement controllers and accounting**

- [ ] **Step 4: Run deterministic synthetic-history benchmark**

- [ ] **Step 5: Commit**

### Task 10: CLI, orchestration and first recursive CPU round

**Files:**
- Create: `massdream/cli.py`
- Create: `massdream/orchestrator.py`
- Create: `tests/test_cli.py`
- Create: `RUNBOOK.md`

**Interfaces:**
- Commands:
  - `python -m massdream.cli import-history --repo-root ...`
  - `python -m massdream.cli dream --policies 4096 --seed 260926`
  - `python -m massdream.cli benchmark --real-fit-budget N`
  - `python -m massdream.cli execute --round-id R --max-workers 4`
  - `python -m massdream.cli cycle --policies 4096 --max-workers 4 --rounds K`
  - `python -m massdream.cli verify`

- [ ] **Step 1: Write failing end-to-end CLI tests**
  - dry dream never fits models;
  - execute appends only realized outcomes;
  - one cycle performs dream→screen→schedule→execute→append→redream;
  - official champion file hash remains unchanged;
  - interrupted cycle resumes without duplicate fit;
  - controller benchmark consumes the configured matched budget.

- [ ] **Step 2: Verify red**

- [ ] **Step 3: Implement orchestration with append-only round state**

- [ ] **Step 4: Run full unit/integration suite**

Run:
```bash
pytest -q
python -m massdream.cli import-history --repo-root ../..
python -m massdream.cli dream --policies 4096 --seed 260926
python -m massdream.cli verify
```

- [ ] **Step 5: Execute controller benchmark on the rebuilt historical graph**

No new model-fit claim until the benchmark report exists.

- [ ] **Step 6: Start first real CPU recursive round**
  - Launch multiple islands concurrently under max_workers=4.
  - Reserve a matched real-fit budget for Fixed and RoundRobin comparisons.
  - Preserve root→child→grandchild budget for protected novel lineages.
  - Append all completed/failed/unknown jobs explicitly.
  - Redream after new realized nodes arrive.

- [ ] **Step 7: Freeze round report and commit**

### Task 11: Verification, code review and GitHub archival

**Files:**
- Create: `verify.py`
- Create: `REPORT.md`
- Create: `STATUS.json`
- Create: `.github/workflows/massdream-v2-verify.yml`

**Interfaces:**
- `python verify.py` must independently recompute fingerprints, graph invariants, replay determinism, budget accounting and frozen-champion hash.

- [ ] **Step 1: Add independent verification tests and workflow**
  - hash all source/data/config inputs;
  - rerun 4096-policy deterministic generation;
  - audit unknown/future leakage;
  - verify matched controller budgets;
  - verify worker cap metadata;
  - confirm `CURRENT_BEST.json` unchanged by research code.

- [ ] **Step 2: Run local verification fresh**

- [ ] **Step 3: Request code review and fix only verified issues**

- [ ] **Step 4: Push verified source/report/status to GitHub**

- [ ] **Step 5: Run GitHub Actions verification and record actual conclusion**

Do not claim cloud verification until its job reports success.

- [ ] **Step 6: Final report**
  - distinguish architecture/search progress from competition score;
  - list all real fits by island/controller;
  - report whether MassDream beat either baseline under matched budget;
  - list any candidate worth later official submission;
  - do not promote `CURRENT_BEST.json` without a new official score.

## Parallel execution map

```
Task 1 shared schema
      ↓
Task 2 history graph
      ↓
 ┌───────────┬────────────┬────────────┐
 Task 3      Task 4       Task 6       Task 7
 frontier    generator    RRSI v2      proposer/teachers
 └─────┬─────┴─────┬──────┴─────┬─────┘
       │           Task 5 replay │
       │                         Task 8 executor
       └──────────────┬───────────┘
                      ↓
               Task 9 benchmark
                      ↓
              Task 10 real cycles
                      ↓
              Task 11 verification
```

Tasks 3, 4, 6 and 7 should be implemented concurrently after Task 2 contracts are fixed. Task 8 can start once Task 1 is stable and merge after Task 7. Real experiments start only after replay, critic, provenance and executor tests are green.

## Self-review result

- **Spec coverage:** all spec sections 1–19 map to Tasks 1–11; no uncovered requirement found.
- **Type consistency:** shared types originate in Task 1; later task interfaces use those names unchanged.
- **Review Focus coverage:** history leakage→Task 2/5; policy collapse→Task 4; specialist loss→Task 3/5; teacher leakage→Task 7; budget mismatch→Task 9.
- **Scope:** although the subsystem has multiple modules, they share one immutable history/policy schema and converge on one recursive cycle; Tasks 3/4/6/7 are deliberately parallel implementation units rather than independent products.
- **Proportion:** plan specifies interfaces/tests/commands without embedding production implementations.
