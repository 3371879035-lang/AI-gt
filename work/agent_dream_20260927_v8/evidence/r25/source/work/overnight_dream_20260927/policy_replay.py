"""Causal, budgeted retrospective replay of actually recorded nightly jobs.

The policy observes a node's score, generalization gap and realized runtime
only after it selects and finishes that node. This compares allocation over a
fixed, retrospectively known candidate menu, not counterfactual model scores.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path


POLICIES = ("baseline_order", "parent_improvement", "structure_diversity", "avoid_overfit")


def _finite(value):
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (ValueError, TypeError):
        return None


def _timestamp(value):
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _group(row):
    return (str(row.get("phase", "unspecified")), str(row.get("seed", "unspecified")))


def _family(row):
    return str(row.get("recipe", {}).get("family", "unspecified"))


def _score(row):
    return _finite(row.get("outcome", {}).get("delta_score"))


def _mean(values):
    return sum(values) / len(values) if values else None


def classify_records(records):
    """Return completed, auditable groups and reasons for excluded history."""
    by_id = {}
    for row in records:
        ident = row.get("id")
        if not isinstance(ident, str) or not ident:
            raise ValueError("Every record requires a nonempty string id")
        if ident in by_id:
            raise ValueError("Duplicate historical id: " + ident)
        by_id[ident] = row
    excluded, valid = {}, {}
    for ident, row in by_id.items():
        reasons = []
        if row.get("status") != "completed":
            reasons.append("not_completed")
        if _score(row) is None:
            reasons.append("missing_finite_observed_score")
        if _finite(row.get("seconds")) is None or float(row["seconds"]) <= 0:
            reasons.append("missing_positive_measured_cost")
        created, started, completed = [_timestamp(row.get(k)) for k in ("created_at", "started_at", "completed_at")]
        if any(v is None for v in (created, started, completed)):
            reasons.append("missing_valid_chronology")
        elif not created <= started <= completed:
            reasons.append("invalid_chronology")
        parent_id = row.get("parent_id")
        if parent_id:
            parent = by_id.get(parent_id)
            if parent is None:
                reasons.append("unsupported_missing_historical_parent")
            elif _group(parent) != _group(row):
                reasons.append("unsupported_cross_phase_or_seed_parent")
            else:
                parent_done = _timestamp(parent.get("completed_at"))
                if parent_done is None or created is None or parent_done > created:
                    reasons.append("unsupported_parent_not_complete_when_proposed")
        if reasons:
            excluded[ident] = {"id": ident, "parent_id": parent_id,
                              "phase": row.get("phase"), "seed": row.get("seed"), "reasons": reasons}
        else:
            valid[ident] = row
    # Descendants of excluded nodes cannot acquire invented rewards or lineage.
    changed = True
    while changed:
        changed = False
        for ident, row in list(valid.items()):
            if row.get("parent_id") and row["parent_id"] not in valid:
                excluded[ident] = {"id": ident, "parent_id": row["parent_id"],
                    "phase": row.get("phase"), "seed": row.get("seed"),
                    "reasons": ["unsupported_parent_excluded"]}
                del valid[ident]
                changed = True
    groups = defaultdict(list)
    for row in valid.values():
        groups[_group(row)].append(row)
    for rows in groups.values():
        rows.sort(key=lambda r: (_timestamp(r["created_at"]), r["id"]))
    return dict(groups), list(excluded.values())


def _priority(public_node, observations, policy):
    """Only public recipe/lineage and already released observations are inputs."""
    family = public_node["family"]
    family_rows = [r for r in observations.values() if r["family"] == family]
    family_score = _mean([r["delta_score"] for r in family_rows])
    parent = observations.get(public_node.get("parent_id"))
    default_order = (public_node["created_at"], public_node["id"])
    if policy == "baseline_order":
        return default_order
    if policy == "structure_diversity":
        return (len(family_rows), *default_order)
    if policy == "parent_improvement":
        if parent is not None:
            grandparent = observations.get(parent.get("parent_id"))
            value = parent["delta_score"] - grandparent["delta_score"] if grandparent else parent["delta_score"]
        else:
            value = family_score if family_score is not None else 0.
        return (-value, *default_order)
    if policy == "avoid_overfit":
        gaps = [r["generalization_gap"] for r in family_rows if r["generalization_gap"] is not None]
        gap = parent["generalization_gap"] if parent and parent["generalization_gap"] is not None else _mean(gaps)
        # Soft ordering term, not a family veto. Unseen families remain eligible.
        expected = parent["delta_score"] if parent else (family_score if family_score is not None else 0.)
        value = expected - .1 * max(0., gap if gap is not None else 0.)
        return (-value, *default_order)
    raise ValueError("Unknown replay policy: " + str(policy))


def replay_group(records, policy, cost_budget):
    """Replay one phase/seed evidence group; costs are worker-seconds, not wall time."""
    if policy not in POLICIES:
        raise ValueError("Unknown policy")
    budget = _finite(cost_budget)
    if budget is None or budget <= 0:
        raise ValueError("cost_budget must be finite and positive")
    if len({_group(row) for row in records}) > 1:
        raise ValueError("Do not combine phase/seed groups in causal replay")
    # A strict separation prevents ranking functions from reading future outcomes.
    public = {r["id"]: {"id": r["id"], "parent_id": r.get("parent_id"),
                       "family": _family(r), "created_at": r["created_at"]} for r in records}
    private = {r["id"]: r for r in records}
    observations, trace, order = {}, [], []
    remaining = set(public)
    spent, best, area, covered = 0., None, 0., 0.
    champion_gain = 0.
    truncated = None
    while remaining and spent < budget:
        available = [public[i] for i in remaining
                     if not public[i]["parent_id"] or public[i]["parent_id"] in observations]
        if not available:
            break
        choice = min(available, key=lambda r: _priority(r, observations, policy))
        ident = choice["id"]
        row = private[ident]
        duration = float(row["seconds"])
        elapsed = min(duration, budget - spent)
        before = best
        if before is not None:
            area += before * elapsed
            covered += elapsed
        spent += elapsed
        order.append(ident)
        if elapsed < duration:
            # Actual cost is revealed by the simulator after selection; no score
            # arrives before that run finishes within the shared replay budget.
            truncated = ident
            trace.append({"id": ident, "status": "budget_exhausted_before_completion",
                          "elapsed_seconds": elapsed, "cost_to_completion": duration,
                          "cumulative_cost": spent, "observed_delta": None,
                          "best_candidate_delta": best, "champion_gain": champion_gain})
            break
        observation = {"id": ident, "parent_id": row.get("parent_id"), "family": _family(row),
            "delta_score": _score(row), "generalization_gap": _finite(row.get("mean_generalization_gap")),
            "seconds": duration}
        observations[ident] = observation
        remaining.remove(ident)
        best = observation["delta_score"] if best is None else max(best, observation["delta_score"])
        champion_gain = max(champion_gain, observation["delta_score"])
        trace.append({"id": ident, "status": "completed", "family": observation["family"],
            "elapsed_seconds": elapsed, "cumulative_cost": spent,
            "observed_delta": observation["delta_score"], "incumbent_before": before,
            "best_candidate_delta": best, "champion_gain": champion_gain,
            "signed_auc_so_far": area if covered else None, "auc_observed_seconds": covered})
    # Continue the attained best over the common horizon when the menu is done.
    if best is not None and spent < budget:
        area += best * (budget - spent)
        covered += budget - spent
    return {"policy": policy, "cost_budget_worker_seconds": budget,
        "actual_executed_worker_seconds": spent, "selected_order": order,
        "completed_order": list(observations), "completed_nodes": len(observations),
        "best_candidate_delta": best, "champion_gain": champion_gain,
        "signed_auc_delta_seconds": area if covered else None,
        "signed_auc_mean_over_observed_time": area / covered if covered else None,
        "auc_observed_seconds": covered, "auc_unobserved_seconds": budget - covered,
        "auc_before_first_completed_observation": None, "truncated_node": truncated,
        "unexecuted_nodes": sorted(remaining), "trace": trace}


def replay_history(records, cost_budget=None):
    groups, excluded = classify_records(records)
    outputs = []
    for (phase, seed), rows in sorted(groups.items()):
        budget = float(cost_budget) if cost_budget is not None else sum(float(r["seconds"]) for r in rows)
        runs = [replay_group(rows, p, budget) for p in POLICIES]
        observed_best = max(_score(r) for r in rows)
        family_diagnostic = {}
        for family in sorted({_family(r) for r in rows}):
            selected = [r for r in rows if _family(r) == family]
            family_diagnostic[family] = {
                "completed_nodes": len(selected),
                "best_signed_delta": max(_score(r) for r in selected),
                "mean_signed_delta": _mean([_score(r) for r in selected]),
                "mean_generalization_gap": _mean([g for r in selected if (g := _finite(r.get("mean_generalization_gap"))) is not None]),
            }
        outputs.append({"evidence_group": {"phase": phase, "seed": seed},
            "evidence_group_independence": "A shared recorded candidate history; policy replays are not independent worlds.",
            "nodes": len(rows), "root_nodes": [r["id"] for r in rows if not r.get("parent_id")],
            "historical_best_signed_delta": observed_best, "historical_champion_gain": max(0., observed_best),
            "policies": runs, "posterior_only_family_diagnostic": family_diagnostic,
            "diagnostic_not_forward_prediction": True})
    return {"schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
        "record_count": len(records), "groups": outputs, "excluded_records": excluded,
        "causality": {
            "unexecuted_reward": None,
            "sorting_uses_only_public_recipe_lineage_and_completed_observations": True,
            "parent_must_complete_in_simulation_before_child": True,
            "actual_cost_revealed_only_after_selection": True,
            "phase_seed_groups_combined": False,
        },
        "limitations": [
            "Retrospective scheduling comparison on actually evaluated nodes, not a full Dream-RSI paper reproduction.",
            "The fixed candidate menu was generated by the actual research path; other policies may have proposed different unseen nodes whose scores remain unknown.",
            "Creation order and explicit parents are preserved, but unrecorded human/agent dependencies are not reconstructed.",
            "Four policy replays reuse each group's same observations and are not independent tests of controller superiority.",
            "Cost is serial worker-seconds, not parallel wall-clock duration; an exhausted run releases no reward.",
            "Negative best-candidate scores are preserved separately from nonnegative champion gain.",
        ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path(__file__).resolve().parent / "runs" / "night01")
    parser.add_argument("--cost-budget", type=float, default=None)
    args = parser.parse_args()
    sources = sorted((args.run_dir / "jobs").glob("*/result.json"))
    records = [json.loads(p.read_text(encoding="utf-8-sig")) for p in sources]
    result = replay_history(records, args.cost_budget)
    result["source_files"] = [{"path": str(p.relative_to(args.run_dir)),
        "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in sources]
    output = args.run_dir / "replay_feedback.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({"output": str(output), "records": len(records), "groups": len(result["groups"]),
                      "excluded": len(result["excluded_records"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
