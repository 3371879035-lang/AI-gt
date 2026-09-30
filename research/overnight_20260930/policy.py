"""Auditable local research feedback and observed-branch policy replay.

This module never trains, generates a model, reads competition labels or uses
official scores. Codex reads its feedback, proposes a real mechanism edit and
freezes the next recipe. Replay reorders *observed* experiments; it does not
predict the result of an unexecuted experiment or simulate parallel hardware.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VERSION = "observed-research-policy-v1"
REQUIRED = (
    "experiment_id", "parent_id", "family", "proposal", "hypothesis",
    "structural_edit", "source_hash", "protocol_hash", "parent_recipe_hash",
    "seed", "split", "expected_splits", "status", "protocol_valid", "metrics",
    "curves_path", "compute_cost", "claims_scope",
)
POLICIES = {
    "exploit": {"mode": "exploit", "attention_fraction": 0.0, "structural_fraction": 0.0},
    "diversity": {"mode": "diversity", "attention_fraction": 0.0, "structural_fraction": 0.0},
    "protected_structure": {
        "mode": "exploit", "attention_fraction": 0.25, "structural_fraction": 0.40,
    },
}


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _mean(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def _sd(values: list[float]) -> float | None:
    return statistics.stdev(values) if len(values) > 1 else None


def context_key(event: dict) -> tuple:
    m = event["metrics"]
    return (event["parent_id"], event["parent_recipe_hash"], event["protocol_hash"],
            event["claims_scope"], event.get("evidence_group", event["protocol_hash"]),
            m["metric_name"], m["direction"], m["unit"], tuple(sorted(event["expected_splits"])))


def run_identity(event: dict) -> str:
    return _digest((event["experiment_id"], event["source_hash"], context_key(event),
                    event.get("recipe_hash"), event["seed"], event["split"]))


def validate_event(event: Any, root: Path | None = None) -> list[str]:
    if not isinstance(event, dict):
        return ["event_not_object"]
    errors = [f"missing:{key}" for key in REQUIRED if key not in event]
    if errors:
        return errors
    for key in ("experiment_id", "parent_id", "family", "hypothesis", "source_hash",
                "protocol_hash", "parent_recipe_hash", "split", "claims_scope"):
        if not isinstance(event[key], str) or not event[key].strip():
            errors.append(f"invalid_string:{key}")
    if not isinstance(event["seed"], int) or isinstance(event["seed"], bool):
        errors.append("seed_not_integer")
    splits = event["expected_splits"]
    if (not isinstance(splits, list) or not splits or any(not isinstance(x, str) for x in splits)
            or len(set(splits)) != len(splits)):
        errors.append("invalid_expected_splits")
    elif event["split"] not in splits:
        errors.append("unexpected_split")
    if event["status"] not in ("completed", "running", "queued", "failed", "blocked", "cancelled"):
        errors.append("unknown_status")
    # Missing, false, 1 and the string 'true' are all ineligible.
    if event["protocol_valid"] is not True:
        errors.append("protocol_not_explicitly_valid")
    if not event["structural_edit"] or not isinstance(event["structural_edit"], (str, dict, list)):
        errors.append("missing_edit_description")
    if not isinstance(event["proposal"], (str, dict)) or not event["proposal"]:
        errors.append("missing_proposal")
    metrics = event["metrics"]
    if not isinstance(metrics, dict):
        errors.append("metrics_not_object")
    else:
        if metrics.get("direction") not in ("lower", "higher"):
            errors.append("metric_direction_required")
        if not isinstance(metrics.get("metric_name"), str) or not metrics.get("metric_name"):
            errors.append("metric_name_required")
        if metrics.get("unit") not in ("fraction", "score_points", "minutes", "tonnes"):
            errors.append("metric_unit_required")
        if "official" in str(metrics.get("metric_name", "")).lower():
            errors.append("official_metric_forbidden")
        for key in ("train", "select", "test", "parent_test"):
            if not _finite(metrics.get(key)):
                errors.append(f"nonfinite_or_missing_metric:{key}")
    cost = event["compute_cost"]
    if not isinstance(cost, dict) or not _finite(cost.get("wall_seconds")) or cost["wall_seconds"] < 0:
        errors.append("nonnegative_wall_seconds_required")
    if not isinstance(event["curves_path"], str) or not event["curves_path"]:
        errors.append("curves_path_required")
    elif root is not None:
        path = Path(event["curves_path"])
        path = (root / path).resolve() if not path.is_absolute() else path.resolve()
        if not path.is_relative_to(root.resolve()):
            errors.append("curves_outside_run_root")
        elif not path.is_file():
            errors.append("curves_file_missing")
    if "observed_history_ids" in event and (
        not isinstance(event["observed_history_ids"], list)
        or any(not isinstance(x, str) for x in event["observed_history_ids"])
    ):
        errors.append("invalid_observed_history_ids")
    if "experiment_order" in event and (not isinstance(event["experiment_order"], int)
                                       or isinstance(event["experiment_order"], bool)):
        errors.append("experiment_order_not_integer")
    for key in ("recipe_hash", "evidence_group"):
        if key in event and (not isinstance(event[key], str) or not event[key]):
            errors.append(f"invalid_string:{key}")
    if str(event["claims_scope"]).lower().startswith("official"):
        errors.append("official_claims_not_local_evidence")
    try:
        _canonical(event)
    except (TypeError, ValueError):
        errors.append("nonfinite_or_nonserializable_event")
    return errors


def load_results(root: Path) -> tuple[list[dict], list[dict], list[dict]]:
    """Only results/ is read; proposals, .ORIGINAL and archives elsewhere are never imported."""
    by_identity: dict[str, list[tuple[dict, str]]] = defaultdict(list)
    excluded, duplicates = [], []
    for path in sorted((root / "results").glob("**/*.json")):
        try:
            event = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            excluded.append({"file": str(path), "reasons": ["unreadable_json"], "detail": str(exc)})
            continue
        errors = validate_event(event, root)
        if isinstance(event, dict) and event.get("status") != "completed":
            errors.append("status_not_completed")
        if errors:
            excluded.append({"file": str(path), "experiment_id": event.get("experiment_id")
                             if isinstance(event, dict) else None, "reasons": errors})
            continue
        by_identity[run_identity(event)].append((event, str(path)))
    accepted = []
    for identity, copies in by_identity.items():
        # Different metrics or recipes sharing an identity are ambiguous: keep neither.
        if len({_digest(event) for event, _ in copies}) > 1:
            excluded.append({"run_identity": identity, "files": [p for _, p in copies],
                             "reasons": ["conflicting_duplicate_run_identity"]})
            continue
        event = dict(copies[0][0])
        event["_run_identity"] = identity
        event["_file"] = copies[0][1]
        accepted.append(event)
        if len(copies) > 1:
            duplicates.append({"run_identity": identity, "retained": copies[0][1],
                               "ignored": [p for _, p in copies[1:]]})
    return accepted, excluded, duplicates


def _gain(event: dict) -> float:
    m = event["metrics"]
    return (m["parent_test"] - m["test"]) * (1 if m["direction"] == "lower" else -1)


def aggregate(events: list[dict]) -> tuple[list[dict], list[dict]]:
    """A seed is one observation only after all expected folds complete."""
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for event in events:
        grouped[(event["experiment_id"], event["source_hash"], context_key(event),
                 event.get("recipe_hash"), event["seed"])].append(event)
    complete, partial = [], []
    for key, rows in grouped.items():
        event = rows[0]
        expected, actual = set(event["expected_splits"]), {r["split"] for r in rows}
        if expected != actual or len(rows) != len(actual):
            partial.append({"experiment_id": event["experiment_id"], "seed": event["seed"],
                            "context_id": _digest(context_key(event)),
                            "complete_splits": sorted(actual), "missing_splits": sorted(expected - actual),
                            "eligible_for_stall_or_replay": False})
            continue
        # A fold must not silently change a hypothesis or family inside one candidate.
        consistency_fields = ("family", "proposal", "hypothesis", "structural_edit", "expected_splits",
                              "observed_history_ids", "experiment_order")
        if any(len({_canonical(r.get(field)) for r in rows}) != 1 for field in consistency_fields):
            partial.append({"experiment_id": event["experiment_id"], "seed": event["seed"],
                            "reason": "fold_metadata_conflict", "eligible_for_stall_or_replay": False})
            continue
        sign = 1 if event["metrics"]["direction"] == "lower" else -1
        complete.append({
            "experiment_id": event["experiment_id"], "seed": event["seed"],
            "context": context_key(event), "context_id": _digest(context_key(event)),
            "source_hash": event["source_hash"], "recipe_hash": event.get("recipe_hash"),
            "family": event["family"], "parent_id": event["parent_id"],
            "hypothesis": event["hypothesis"], "structural_edit": event["structural_edit"],
            "experiment_order": event.get("experiment_order"),
            "observed_history_ids": event.get("observed_history_ids"),
            "mean_fold_gain": statistics.mean(_gain(r) for r in rows),
            "worst_fold_gain": min(_gain(r) for r in rows),
            "fold_gains": {r["split"]: _gain(r) for r in rows},
            "metrics": {k: statistics.mean(r["metrics"][k] for r in rows)
                        for k in ("train", "select", "test", "parent_test")},
            "train_test_gap": statistics.mean(sign * (r["metrics"]["test"] - r["metrics"]["train"])
                                               for r in rows),
            "select_test_gap": statistics.mean(sign * (r["metrics"]["test"] - r["metrics"]["select"])
                                                for r in rows),
            "cost_work_seconds": sum(r["compute_cost"]["wall_seconds"] for r in rows),
            "curves_paths": [r["curves_path"] for r in rows],
            "run_identities": [r["_run_identity"] for r in rows],
        })
    candidates: dict[tuple, list[dict]] = defaultdict(list)
    for seed in complete:
        candidates[(seed["experiment_id"], seed["source_hash"], seed["context_id"], seed["recipe_hash"])].append(seed)
    out = []
    for seeds in candidates.values():
        first = seeds[0]
        gains = [s["mean_fold_gain"] for s in seeds]
        entry = {k: first[k] for k in ("experiment_id", "source_hash", "recipe_hash", "context_id", "context",
                                       "family", "parent_id", "hypothesis", "structural_edit")}
        orders = {s["experiment_order"] for s in seeds}
        histories = {_canonical(s["observed_history_ids"]) for s in seeds}
        entry.update({
            "candidate_key": _digest([entry[k] for k in ("experiment_id", "source_hash", "context_id", "recipe_hash")]),
            "experiment_order": first["experiment_order"] if len(orders) == 1 else None,
            "observed_history_ids": first["observed_history_ids"] if len(histories) == 1 else None,
            "complete_seed_count": len(seeds), "seeds": sorted(s["seed"] for s in seeds),
            "mean_fold_gain": statistics.mean(gains), "seed_gain_sd": _sd(gains),
            "min_seed_gain": min(gains), "max_seed_gain": max(gains),
            "all_seeds_positive": all(g > 0 for g in gains),
            "worst_fold_gain": min(s["worst_fold_gain"] for s in seeds),
            "train_test_gap": statistics.mean(s["train_test_gap"] for s in seeds),
            "select_test_gap": statistics.mean(s["select_test_gap"] for s in seeds),
            "mean_fold_metrics": {k: statistics.mean(s["metrics"][k] for s in seeds)
                                  for k in ("train", "select", "test", "parent_test")},
            "cost_work_seconds": sum(s["cost_work_seconds"] for s in seeds),
            "seed_runs": seeds,
            "uncertainty_note": "Seed dispersion measures algorithm randomness on reused data, not independent datasets.",
            "aggregation": "equal-weight mean of paired fold metrics, not a pooled WMAPE",
            "counterfactual_unknown_branch_outcome": None,
        })
        out.append(entry)
    return sorted(out, key=lambda x: (x["context_id"], _order(x))), partial


def _order(candidate: dict) -> tuple:
    order = candidate.get("experiment_order")
    return (order if isinstance(order, (float, int)) and not isinstance(order, bool) else math.inf,
            candidate["experiment_id"], candidate["candidate_key"])


def _is_attention(candidate: dict) -> bool:
    return "attention" in candidate["family"].lower()


def replay(candidates: list[dict], policy: dict, budget_seconds: float | None = None,
           verified_external_history: set[str] | None = None) -> dict:
    """Outcomes are revealed only after selection, with proposal ancestry respected."""
    if not candidates:
        return {"status": "evidence_insufficient", "reason": "no_complete_experiments", "trace": []}
    if len({c["context_id"] for c in candidates}) != 1:
        raise ValueError("Replay contexts must never be mixed")
    if any(c["observed_history_ids"] is None or c["experiment_order"] is None for c in candidates):
        return {"status": "evidence_insufficient", "reason": "launch_observation_set_or_order_missing", "trace": []}
    if len({c["experiment_id"] for c in candidates}) != len(candidates):
        return {"status": "evidence_insufficient", "reason": "experiment_id_reused_for_distinct_recipe_or_source", "trace": []}
    available_ids = {c["experiment_id"] for c in candidates}
    budget = sum(c["cost_work_seconds"] for c in candidates) if budget_seconds is None else budget_seconds
    pending = sorted(candidates, key=_order)
    # A context can start after valid research in another parent context. Those
    # recorded prerequisites are warm-start knowledge, not outcomes or gains
    # transferred to this context. Missing/invalid prerequisites stay blocked.
    external = set(verified_external_history or ()) - available_ids
    declared_external = set().union(*(set(c['observed_history_ids']) for c in candidates)) & external
    seen, trace, family_cost, family_gain = set(declared_external), [], defaultdict(float), defaultdict(list)
    spent, attention_spent, structural_spent, signed_best, positive_best, area = 0.0, 0.0, 0.0, None, 0.0, 0.0
    first_positive_cost = None
    while pending:
        eligible = []
        for node in pending:
            dependencies = set(node["observed_history_ids"])
            if node["parent_id"] in available_ids:
                dependencies.add(node["parent_id"])
            # Unknown prerequisite results cannot be invented, even for a known child.
            if dependencies <= seen and spent + node["cost_work_seconds"] <= budget + 1e-9:
                eligible.append(node)
        if not eligible:
            break
        attentions = [n for n in eligible if _is_attention(n)]
        structures = [n for n in eligible if n["structural_edit"] and not _is_attention(n)]
        if attentions and attention_spent < policy["attention_fraction"] * budget:
            pool, decision = attentions, "protected_attention_budget"
        elif structures and structural_spent < policy["structural_fraction"] * budget:
            pool, decision = structures, "protected_other_structure_budget"
        else:
            pool, decision = eligible, policy["mode"]
        if policy["mode"] == "diversity":
            chosen = min(pool, key=lambda n: (family_cost[n["family"]], _order(n)))
        else:
            # The node's own outcome is absent from this key. Only revealed family
            # outcomes may affect it; negative gains remain negative, not zero.
            chosen = min(pool, key=lambda n: (-(_mean(family_gain[n["family"]]) or 0.0), _order(n)))
        visible_before = sorted(seen)
        cost, gain = chosen["cost_work_seconds"], chosen["mean_fold_gain"]
        area += positive_best * cost
        spent += cost
        family_cost[chosen["family"]] += cost
        family_gain[chosen["family"]].append(gain)
        attention_spent += cost if _is_attention(chosen) else 0.0
        structural_spent += cost if not _is_attention(chosen) and chosen["structural_edit"] else 0.0
        signed_best = gain if signed_best is None else max(signed_best, gain)
        positive_best = max(positive_best, gain)
        if gain > 0 and first_positive_cost is None:
            first_positive_cost = spent
        seen.add(chosen["experiment_id"])
        pending.remove(chosen)
        trace.append({"experiment_id": chosen["experiment_id"], "visible_before": visible_before,
                      "decision": decision, "cost_work_seconds": cost, "cumulative_work_seconds": spent,
                      "revealed_local_parent_gain": gain, "best_observed_signed_gain": signed_best,
                      "best_observed_positive_gain": positive_best})
    return {
        "status": "observed_branch_replay_only", "policy": policy, "trace": trace,
        "consumed_work_seconds": spent, "budget_work_seconds": budget,
        "first_positive_discovery_work_seconds": first_positive_cost,
        "best_observed_signed_gain": signed_best, "positive_discovery_area": area,
        "unvisited_experiments": [n["experiment_id"] for n in pending],
        "verified_external_warm_start_ids": sorted(declared_external),
        "external_prerequisite_cost_scope": "Previously completed external-context history is held fixed; costs and gains are not mixed with this context.",
        "new_branch_forecast": None, "parallel_wall_time_forecast": None,
        "limits": ["Historical completed outcomes reused; no new model trained by replay.",
                   "Work seconds sum measured fold wall times; they are not parallel elapsed time.",
                   "Different folds/seeds on these rows do not create independent historical worlds."],
    }


def build_feedback(root: str | Path, budget_seconds: float | None = None) -> dict:
    root = Path(root).resolve()
    events, excluded, duplicates = load_results(root)
    candidates, partial = aggregate(events)
    contexts: dict[str, list[dict]] = defaultdict(list)
    families: dict[tuple, list[dict]] = defaultdict(list)
    for candidate in candidates:
        contexts[candidate["context_id"]].append(candidate)
        families[(candidate["context_id"], candidate["family"])].append(candidate)
    family_feedback, requests = [], []
    for (context, family), members in sorted(families.items()):
        members = sorted(members, key=_order)
        ordered = all(m["experiment_order"] is not None for m in members)
        tail = 0
        if ordered:
            for member in reversed(members):
                if member["mean_fold_gain"] > 0:
                    break
                tail += 1
        state = {"context_id": context, "family": family,
                 "observed_experiments": [m["experiment_id"] for m in members],
                 "consecutive_nonpositive_edits": tail if ordered else None,
                 "best_signed_mean_gain": max(m["mean_fold_gain"] for m in members),
                 "protected_exploration_eligible": "attention" in family.lower(),
                 "next_action": "mechanism_rewrite_required" if tail >= 2 else "review_actual_curves_and_residuals"}
        family_feedback.append(state)
        if tail >= 2:
            requests.append({"type": "mechanism_pivot", "family": family, "context_id": context,
                             "after_experiments": state["observed_experiments"][-3:],
                             "requirement": "Codex must formulate a different representation, objective or training mechanism; changing only seed/epochs/blend is not a new mechanism. Attention budget remains available for a new mechanism."})
    for candidate in candidates:
        if candidate["complete_seed_count"] >= 2 and candidate["max_seed_gain"] <= 0:
            requests.append({"type": "valid_nonpositive_mechanism_pivot", "experiment_id": candidate["experiment_id"],
                             "family": candidate["family"],
                             "requirement": "Two complete seeds show no positive paired local gain. A mechanism change or different origin is justified now; no significance hurdle or additional blind seed sweep is required. This rejects this recipe, not the entire family."})
        if candidate["complete_seed_count"] < 2:
            requests.append({"type": "seed_confirmation_missing", "experiment_id": candidate["experiment_id"],
                             "requirement": "One complete seed is exploratory evidence; confirm a frozen promising mechanism on additional seeds before final recommendation."})
        if candidate["train_test_gap"] > 0:
            requests.append({"type": "read_generalization_curves", "experiment_id": candidate["experiment_id"],
                             "train_test_gap": candidate["train_test_gap"],
                             "requirement": "Read curves before interpreting the gap. A positive gap alone is not a causal proof of overfitting; compare the matching parent and inner early-stop behavior."})
    if excluded:
        requests.append({"type": "repair_or_explain_invalid_evidence", "count": len(excluded),
                         "requirement": "Do not count invalid/missing-protocol records as failures or successes; preserve their reason and repair the underlying run contract."})
    verified_history={c['experiment_id'] for c in candidates}
    replays = {context: {name: replay(nodes, policy, budget_seconds, verified_history) for name, policy in POLICIES.items()}
               for context, nodes in sorted(contexts.items())}
    return {
        "schema_version": VERSION, "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_root": str(root), "eligible_fold_runs": len(events), "completed_candidates": candidates,
        "partial_candidates": partial, "excluded_records": excluded, "duplicate_records": duplicates,
        "family_feedback": family_feedback, "codex_research_requests": requests,
        "policy_replay": replays,
        "multi_world_policy_selection": {"status": "evidence_insufficient",
            "reason": "This overnight dataset is reused across folds and seeds. No independent historical-world policy validation is established.",
            "automatic_winner": None},
        "next_hypothesis_requirements": [
            "Read completed feedback plus representative train/select curves and paired local parent residuals.",
            "Write a falsifiable hypothesis with source, recipe, protocol and parent hashes; record the launch-visible experiment IDs.",
            "Separate new representation/objective/mechanism from seed or epoch changes; retain an interpretable control.",
            "Freeze inner selection before evaluating outer development; historically reused outer data are not an untouched external test.",
            "After two or three substantive nonpositive edits, rewrite the mechanism or switch origin; protect Attention exploration.",
            "Unknown outcomes stay null. No fixed parameter rotation is described as autonomous research.",
        ],
        "official_scores_used_for_selection": False,
        "execution_boundary": "Codex authors the next hypothesis and source/recipe edit after feedback; this module audits and replays observed scheduling only.",
    }


def write_feedback(root: str | Path, budget_seconds: float | None = None) -> dict:
    root = Path(root).resolve()
    feedback = build_feedback(root, budget_seconds)
    output = root / "feedback.json"
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(feedback, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(output)
    return feedback


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["feedback"])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--budget-seconds", type=float)
    args = parser.parse_args()
    if args.budget_seconds is not None and args.budget_seconds < 0:
        parser.error("budget must be nonnegative")
    result = write_feedback(args.root, args.budget_seconds)
    print(json.dumps({"output": str(args.root / "feedback.json"),
                      "completed_candidates": len(result["completed_candidates"]),
                      "partial_candidates": len(result["partial_candidates"]),
                      "excluded_records": len(result["excluded_records"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
