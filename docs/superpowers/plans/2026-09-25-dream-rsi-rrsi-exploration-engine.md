# Dream-RSI × RRSI Exploration Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an auditable exploration-policy engine that imports realized competition history, replays explicit search policies over discovery trees, mutates those policies, and applies RRSI-style trajectory regularization without touching the official champion pointer.

**Architecture:** The engine lives in `work/dream_rrsi_exploration_engine_20260925/` as a self-contained Python package. Immutable discovery nodes feed a replay simulator; serializable policy objects choose branches and allocate risk-island budgets; RRSI history/critic/pruner modules constrain search trajectory; a CLI imports existing history and produces replay comparison reports.

**Tech Stack:** Python 3.12+, standard library dataclasses/json/pathlib/hashlib/random, pytest. No new ML dependency is required for Milestone 1.

**Spec:** `docs/superpowers/specs/2026-09-25-dream-rsi-rrsi-exploration-engine-design.md`

## Global Constraints

- Milestone 1 does **not** train a new competition model and does not modify `CURRENT_BEST.json`.
- Replay may use only realized node outcomes; unknown proposals must remain unknown.
- Current deployed policy is always included in replay comparison.
- Policies are deterministic under a fixed seed and fully serializable.
- High-risk/novelty lanes retain reserved budget even when short-term gains are weak.
- A critic may reject leakage, invalid provenance or duplicates, but never reject solely because a candidate is far from the incumbent prediction vector.
- All imported partial history must be explicitly marked `historical_partial`.
- Historical official leaderboard scores are descriptive metadata only, never pre-submission pseudo-labels.

## Review Focus

1. **Unknown-node leakage:** replay must never inspect `score` for `status="unknown"`; owning tests live in Task 3.
2. **Future-completion leakage:** a replay step can only see nodes completed before that launch timestamp; owning tests live in Task 3.
3. **Policy disappearance:** the incumbent deployed policy must remain a candidate in every dream round; owning tests live in Task 6.
4. **Duplicate/cosmetic edits:** recipe fingerprints must reject metadata-only duplicates while preserving structurally distinct recipes; owning tests live in Task 4.
5. **Partial historical imports:** missing launch order or parent metadata must restrict replay rather than fabricate it; owning tests live in Task 5.

---

### Task 1: Package skeleton, immutable schemas, and deterministic fingerprints

**Files:**
- Create: `work/dream_rrsi_exploration_engine_20260925/engine/__init__.py`
- Create: `work/dream_rrsi_exploration_engine_20260925/engine/schema.py`
- Create: `work/dream_rrsi_exploration_engine_20260925/tests/test_schema.py`
- Create: `work/dream_rrsi_exploration_engine_20260925/requirements.txt`

**Interfaces:**
- Produces `DiscoveryNode`, `DiscoveryTree`, `Policy`, `IslandBudget`, `ReplayResult`, and `recipe_fingerprint(recipe: Mapping[str, Any]) -> str`.

- [ ] **Step 1: Write failing schema tests**

```python
from dataclasses import FrozenInstanceError
import pytest
from engine.schema import DiscoveryNode, Policy, recipe_fingerprint

def test_discovery_node_is_immutable():
    node = DiscoveryNode(
        node_id="n1", parent_node_ids=(), round_id="r1",
        proposal_component="time", hypothesis="h",
        recipe={"alpha": 1, "note": "ignored metadata"},
        risk_lane="aggressive", family="svr", targets=("time",),
        split_id="s1", cost=2.0, launched_at=1.0, completed_at=2.0,
        status="completed", score_gain=0.01,
    )
    with pytest.raises(FrozenInstanceError):
        node.status = "unknown"

def test_recipe_fingerprint_ignores_cosmetic_metadata():
    a = {"family":"svr","C":3.0,"note":"x","lineage":"A"}
    b = {"family":"svr","C":3.0,"note":"y","lineage":"B"}
    assert recipe_fingerprint(a) == recipe_fingerprint(b)
    assert recipe_fingerprint({"family":"svr","C":4.0}) != recipe_fingerprint(a)

def test_policy_round_trip_is_exact():
    p = Policy.default()
    assert Policy.from_dict(p.to_dict()) == p
```

- [ ] **Step 2: Run red test**

Run:

```bash
cd work/dream_rrsi_exploration_engine_20260925
pytest -q tests/test_schema.py
```

Expected: import failure because `engine.schema` does not yet exist.

- [ ] **Step 3: Implement minimal immutable schemas**

Implement frozen dataclasses, canonical JSON serialization and fingerprinting. Fingerprint must recursively remove keys `note`, `lineage`, `display_name`, `created_at`, and `parent_label` before hashing.

- [ ] **Step 4: Run green test**

Run the same pytest command. Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add work/dream_rrsi_exploration_engine_20260925
git commit -m "feat: add exploration engine schemas"
```

### Task 2: RRSI edit history, annealed budget, stall detection, novelty, and pruner

**Files:**
- Create: `work/dream_rrsi_exploration_engine_20260925/engine/history.py`
- Create: `work/dream_rrsi_exploration_engine_20260925/tests/test_history.py`

**Interfaces:**
- Consumes `Policy` and recipe fingerprints from Task 1.
- Produces `History`, `EditRecord`, `edit_budget(round_index, stalled)`, `exploration_directive(history, components)`, and `prune_set(history)`.

- [ ] **Step 1: Write failing tests**

```python
from engine.history import History, EditRecord, edit_budget

def test_stall_redirects_to_untried_component():
    h = History(stall_window=3)
    for i in range(3):
        h.append(EditRecord(i, ("time",), f"h{i}", "x", 0.0, 1.0, False))
    d = h.exploration(("time","iron","symbolic"))
    assert d.stalled is True
    assert "iron" in d.untried or "symbolic" in d.untried

def test_edit_budget_expands_when_stalled():
    assert edit_budget(round_index=6, stalled=True) > edit_budget(round_index=6, stalled=False)

def test_pruner_does_not_remove_recent_winner():
    h = History(stall_window=3)
    h.append(EditRecord(0, ("time",), "good", "a", 0.02, 1.0, True))
    assert "time" not in h.prune_set()
```

- [ ] **Step 2: Verify red**
- [ ] **Step 3: Implement append-only history and deterministic rules**
- [ ] **Step 4: Verify green**
- [ ] **Step 5: Commit with `feat: add RRSI trajectory history`**

### Task 3: Replay simulator with launch-time information boundaries

**Files:**
- Create: `work/dream_rrsi_exploration_engine_20260925/engine/replay.py`
- Create: `work/dream_rrsi_exploration_engine_20260925/tests/test_replay.py`

**Interfaces:**
- Consumes `DiscoveryTree` and `Policy`.
- Produces `replay(tree, policy, seed) -> ReplayResult` and `replay_pool(trees, policy, seed) -> ReplayResult`.

- [ ] **Step 1: Write failing tests for unknown/future leakage and cost charging**

```python
from engine.schema import DiscoveryNode, DiscoveryTree, Policy
from engine.replay import replay

def test_replay_never_reads_unknown_outcome():
    tree = DiscoveryTree("t", (
        DiscoveryNode.simple("root", status="completed", score_gain=0.0, launched_at=0, completed_at=1),
        DiscoveryNode.simple("u", parents=("root",), status="unknown", score_gain=None, launched_at=2, completed_at=None),
    ))
    r = replay(tree, Policy.default(), seed=7)
    assert "u" not in r.observed_node_ids

def test_future_completion_is_not_visible_at_launch():
    tree = DiscoveryTree("t", (
        DiscoveryNode.simple("a", status="completed", score_gain=0.01, launched_at=0, completed_at=10),
        DiscoveryNode.simple("b", status="completed", score_gain=0.02, launched_at=5, completed_at=6),
    ))
    r = replay(tree, Policy.default(max_nodes=2), seed=7)
    assert r.trace[0].visible_completed_ids == ()

def test_replay_cost_equals_all_realized_nodes_traversed():
    tree = DiscoveryTree.chain([("a",1.5,0.01),("b",2.5,0.02)])
    r = replay(tree, Policy.default(max_nodes=2), seed=0)
    assert r.total_cost == 4.0
```

- [ ] **Step 2: Verify red**
- [ ] **Step 3: Implement deterministic subtree replay**
- [ ] **Step 4: Verify green and add replay-pool aggregation test across two trees**
- [ ] **Step 5: Commit with `feat: add discovery-tree replay simulator`**

### Task 4: Critic, duplicate rejection, noise floor, cost rule, and reversible pruning

**Files:**
- Create: `work/dream_rrsi_exploration_engine_20260925/engine/critic.py`
- Create: `work/dream_rrsi_exploration_engine_20260925/tests/test_critic.py`

**Interfaces:**
- Produces `Critic.review(node, history) -> CriticVerdict` and `SelectionRule.accept(incumbent, candidate, noise_floor, cost_rate) -> bool`.

- [ ] **Step 1: Write failing tests**

```python
from engine.critic import Critic, SelectionRule
from engine.schema import DiscoveryNode

def test_critic_rejects_validation_label_leakage():
    n = DiscoveryNode.simple("x", recipe={"uses_validation_labels": True})
    assert Critic().review(n).accepted is False

def test_critic_does_not_reject_distance_from_incumbent():
    n = DiscoveryNode.simple("x", recipe={"prediction_distance": 999.0})
    assert Critic().review(n).accepted is True

def test_noise_floor_blocks_tiny_gain():
    rule = SelectionRule(noise_floor=0.002, cost_rate=0.0)
    assert rule.accept(0.0, 0.001, incumbent_cost=1.0, candidate_cost=1.0) is False
```

- [ ] **Step 2: Verify red**
- [ ] **Step 3: Implement explicit leakage/provenance rules, duplicate fingerprint check, noise/cost selection**
- [ ] **Step 4: Verify green, including explicit revival of pruned component**
- [ ] **Step 5: Commit with `feat: add RRSI critic and selection rules`**

### Task 5: Historical importers and partial-history restrictions

**Files:**
- Create: `work/dream_rrsi_exploration_engine_20260925/engine/import_history.py`
- Create: `work/dream_rrsi_exploration_engine_20260925/tests/test_import_history.py`
- Create: `work/dream_rrsi_exploration_engine_20260925/config/history_sources.json`

**Interfaces:**
- Produces `import_report(path) -> DiscoveryTree`, `import_official_lineage(...) -> DiscoveryTree`, and `build_bootstrap_pool(repo_root) -> tuple[DiscoveryTree,...]`.

- [ ] **Step 1: Write failing tests**

```python
from engine.import_history import normalize_partial_node

def test_partial_history_never_fabricates_parent_or_launch_order():
    n = normalize_partial_node({"candidate":"X","gain":0.003})
    assert n.history_quality == "historical_partial"
    assert n.parent_node_ids == ()
    assert n.launched_at is None

def test_unknown_historical_proposal_remains_unknown():
    n = normalize_partial_node({"candidate":"X","executed":False})
    assert n.status == "unknown"
    assert n.score_gain is None
```

- [ ] **Step 2: Verify red**
- [ ] **Step 3: Implement importers for greedy audit, mechanism replay, V16→V18E official lineage, V18A, V19A/B, heterogeneous-risk and independent-origin summaries**
- [ ] **Step 4: Verify green and save deterministic bootstrap-pool JSON**
- [ ] **Step 5: Commit with `feat: import realized discovery history`**

### Task 6: Policy mutation generator and dreaming comparison

**Files:**
- Create: `work/dream_rrsi_exploration_engine_20260925/engine/dream.py`
- Create: `work/dream_rrsi_exploration_engine_20260925/tests/test_dream.py`

**Interfaces:**
- Produces `mutate_policy(policy, history, seed, count) -> tuple[Policy,...]` and `dream(pool, incumbent_policy, history, seed, count) -> DreamReport`.

- [ ] **Step 1: Write failing tests**

```python
from engine.dream import dream, mutate_policy
from engine.schema import Policy

def test_incumbent_policy_is_always_candidate(sample_pool, empty_history):
    p = Policy.default()
    report = dream(sample_pool, p, empty_history, seed=3, count=8)
    assert p.policy_id in [x.policy.policy_id for x in report.candidates]

def test_mutations_reserve_high_risk_budget(empty_history):
    p = Policy.default()
    ms = mutate_policy(p, empty_history, seed=4, count=20)
    assert all(m.island_budget["aggressive"] >= p.min_high_risk_share for m in ms)

def test_fixed_seed_is_deterministic(sample_pool, empty_history):
    p = Policy.default()
    assert dream(sample_pool,p,empty_history,11,12).to_dict() == dream(sample_pool,p,empty_history,11,12).to_dict()
```

- [ ] **Step 2: Verify red**
- [ ] **Step 3: Implement DSL mutation operators from the spec**
- [ ] **Step 4: Implement multi-tree replay objective: best gain, AUC best-so-far, cost-to-useful, tail loss, structural novelty, duplicate avoidance**
- [ ] **Step 5: Verify green including stall-driven shift toward untried components**
- [ ] **Step 6: Commit with `feat: evolve exploration policies by replay`**

### Task 7: CLI, bootstrap replay report, and milestone verification

**Files:**
- Create: `work/dream_rrsi_exploration_engine_20260925/engine/cli.py`
- Create: `work/dream_rrsi_exploration_engine_20260925/tests/test_cli.py`
- Create: `work/dream_rrsi_exploration_engine_20260925/README.md`
- Generate: `work/dream_rrsi_exploration_engine_20260925/results/bootstrap_pool.json`
- Generate: `work/dream_rrsi_exploration_engine_20260925/results/dream_report.json`
- Generate: `work/dream_rrsi_exploration_engine_20260925/results/DREAM_REPORT.md`

**Interfaces:**
- CLI commands:
  - `python -m engine.cli import-history --repo-root ../../..`
  - `python -m engine.cli dream --pool results/bootstrap_pool.json --seed 260925 --candidates 256`
  - `python -m engine.cli verify`

- [ ] **Step 1: Write failing CLI tests**

```python
def test_dream_cli_keeps_incumbent(tmp_path, run_cli):
    run_cli("import-history", "--repo-root", REPO_ROOT, "--output", tmp_path/"pool.json")
    run_cli("dream", "--pool", tmp_path/"pool.json", "--output", tmp_path/"dream.json", "--seed", "260925", "--candidates", "32")
    data = json.loads((tmp_path/"dream.json").read_text())
    assert data["incumbent_policy_id"] in [x["policy_id"] for x in data["candidates"]]
```

- [ ] **Step 2: Verify red**
- [ ] **Step 3: Implement CLI and human-readable report writer**
- [ ] **Step 4: Run complete test suite**

Run:

```bash
cd work/dream_rrsi_exploration_engine_20260925
pytest -q
```

Expected: all tests pass.

- [ ] **Step 5: Run actual bootstrap import and 256-policy dream**

```bash
python -m engine.cli import-history --repo-root ../../.. --output results/bootstrap_pool.json
python -m engine.cli dream --pool results/bootstrap_pool.json --output results/dream_report.json --seed 260925 --candidates 256
python -m engine.cli verify
```

Expected: exit 0; report explicitly lists realized-tree count, partial-tree count, candidate-policy count, incumbent-policy replay score, winning policy replay score, unknown-node count and all RRSI warnings.

- [ ] **Step 6: Fresh verification before completion**

Delete only generated caches, rerun `pytest -q` and the three CLI commands, then inspect `git diff --check`.

- [ ] **Step 7: Commit**

```bash
git add work/dream_rrsi_exploration_engine_20260925
git commit -m "feat: add Dream-RSI RRSI exploration policy engine"
```

## Self-review

- Spec coverage: discovery tree, policy DSL, replay, policy improver, RRSI history/edit budget/stall/critic/noise/cost/pruning, seven search islands, bootstrap import, deterministic tests and CLI are all assigned to tasks.
- Placeholder scan: no implementation step is left as TBD/TODO.
- Type consistency: all later modules consume the Task 1 schema types; replay returns `ReplayResult`; dreaming consumes replay results.
- Review Focus coverage: unknown outcomes and future completions are tested in Task 3; incumbent policy preservation in Task 6; duplicate fingerprints in Task 1/4; partial imports in Task 5.
