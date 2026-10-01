"""Small, executable feedback -> policy mutation -> prefix replay -> deployment loop.

Only recorded local outcomes are replayed. Codex authors model hypotheses/code;
this module evolves scheduling coefficients, budgets and mechanism retirement.
It neither trains nor calls a model/API, and it never reads platform receipts.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics

SCHEMA = "exploration_20261001_v1"
PROJECTION_RULE = "frozen_task_weights_weighted_wmape_v1"
PARAMETERS = {
    "exploit_weight": (0.0, 2.0), "novelty_weight": (0.0, 2.0),
    "cost_power": (0.0, 1.0), "attention_reserve": (0.15, 0.45),
    "independent_reserve": (0.05, 0.40), "stall_patience": (2, 3),
    "edit_budget": (1, 3),
}


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(x):
    return hashlib.sha256(canonical(x).encode("utf-8")).hexdigest()


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _weights(values):
    if (not isinstance(values, (list, tuple)) or len(values) != 2
            or any(not finite(x) or x < 0 for x in values) or sum(values) <= 0):
        raise ValueError("invalid_task_weights")
    return [float(x) / sum(values) for x in values]


def _weighted_metric(full, weights):
    if not isinstance(full, dict) or any(not finite(full.get(k)) for k in ("wmape_iron", "wmape_time")):
        raise ValueError("missing_or_invalid_full_metrics")
    return sum(w * full[k] for w, k in zip(weights, ("wmape_iron", "wmape_time")))


def project_record(record, root=None, raw_record_sha256=None):
    """Non-destructive view of a raw worker result using its frozen objective."""
    projected = deepcopy(record)
    if not isinstance(record, dict) or record.get("status") != "completed":
        return projected
    if record.get("feedback_projection", {}).get("projection_rule") == PROJECTION_RULE:
        return projected
    provenance = {"projection_rule": PROJECTION_RULE,
                  "raw_record_sha256": raw_record_sha256 or digest(record),
                  "raw_hash_encoding": "file_bytes" if raw_record_sha256 else "canonical_json",
                  "experiment_id": record.get("experiment_id"), "job_id": record.get("job_id"),
                  "seed": record.get("seed"), "split": record.get("split")}
    metrics = projected.get("metrics", {})
    has_full_metrics = isinstance(metrics, dict) and any(k in metrics for k in ("train_full", "test_full"))
    declared = record.get("task_weights", record.get("objective_weights"))
    job = None
    try:
        if root is not None and record.get("job_id"):
            job_id = record["job_id"]
            if not isinstance(job_id, str) or Path(job_id).name != job_id or "/" in job_id or "\\" in job_id:
                raise ValueError("invalid_job_id")
            path = Path(root) / "jobs" / (job_id + ".json")
            if path.exists():
                job_bytes = path.read_bytes()
                job = json.loads(job_bytes.decode("utf-8-sig"))
                for key in ("job_id", "experiment_id", "seed", "recipe_hash", "source_hash", "protocol_hash", "parent_recipe_hash"):
                    if key in record and key in job and record[key] != job[key]:
                        raise ValueError("frozen_job_mismatch:" + key)
                frozen = job.get("config", {}).get("task_weights")
                if frozen is None:
                    raise ValueError("frozen_job_missing_task_weights")
                if declared is not None and _weights(declared) != _weights(frozen):
                    raise ValueError("record_frozen_job_objective_mismatch")
                declared = frozen
                provenance.update(weights_source="frozen_job", job_path=str(path.resolve()),
                                  frozen_job_sha256=hashlib.sha256(job_bytes).hexdigest())
        if declared is None:
            if has_full_metrics:
                raise ValueError("full_metrics_need_frozen_or_record_task_weights")
            # Older generic single-metric imports have no dual-target data.
            provenance.update(projection_rule="legacy_scalar_unchanged", status="passthrough")
            projected["feedback_projection"] = provenance
            return projected
        weights = _weights(declared)
        if "weights_source" not in provenance: provenance["weights_source"] = "worker_record"
        for scalar, full_key in (("train", "train_full"), ("select", "select_full"),
                                 ("test", "test_full"), ("parent_test", "parent_full")):
            metrics[scalar] = _weighted_metric(metrics.get(full_key), weights)
        metric_name = "wmape_time" if weights == [0., 1.] else "wmape_mean"
        metrics.update(metric_name=metric_name, direction="lower", unit="fraction")
        test_full, parent_full = metrics["test_full"], metrics["parent_full"]
        # This full-score diagnostic remains comparable for either objective.
        score_delta = 50. * sum(parent_full[k] - test_full[k] for k in ("wmape_iron", "wmape_time"))
        existing_delta = metrics.get("score_delta_vs_same_local_parent")
        if existing_delta is not None and (not finite(existing_delta) or abs(existing_delta - score_delta) > 1e-7):
            raise ValueError("full_score_delta_mismatch")
        if "score" in test_full and "score" in parent_full:
            if (not finite(test_full["score"]) or not finite(parent_full["score"])
                    or abs(test_full["score"] - parent_full["score"] - score_delta) > 1e-7):
                raise ValueError("full_score_formula_mismatch")
        metrics["score_delta_vs_same_local_parent"] = existing_delta if existing_delta is not None else score_delta
        projected["task_weights"] = list(declared)
        projected["objective_weights"] = weights
        projected["objective"] = metric_name
        provenance.update(status="projected", task_weights=list(declared), normalized_weights=weights,
                          target_objective=metric_name, score_delta_scope="same_local_parent_full_two_target_score",
                          iron_inherited_from_parent=abs(test_full["wmape_iron"] - parent_full["wmape_iron"]) <= 1e-12)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        # Invalid metadata must not silently fall back to the old Time scalar.
        projected["protocol_valid"] = False
        provenance.update(status="excluded_projection_error", error=str(exc))
    projected["feedback_projection"] = provenance
    return projected


def _load_records(root):
    root = Path(root)
    records = []
    for path in sorted((root / "results").glob("*.json")):
        try:
            raw = path.read_bytes()
            record = json.loads(raw.decode("utf-8-sig"))
            records.append(project_record(record, root, hashlib.sha256(raw).hexdigest()))
        except (OSError, ValueError):
            records.append({"status": "unreadable", "file": str(path)})
    return records


def local_evidence_hash(record):
    """Only approved local evidence may affect mutation randomness or replay."""
    keys = ("experiment_id", "parent_id", "parent_recipe_hash", "protocol_hash", "source_hash",
            "recipe_hash", "family", "seed", "split", "expected_splits", "structural_edit",
            "hypothesis", "observed_history_ids", "experiment_order", "mechanism_id",
            "mechanism_parent_experiment", "estimated_cost_seconds", "selected_epochs", "tags")
    projection = {k: record.get(k) for k in keys}
    projection["metrics"] = {k: record["metrics"].get(k)
                             for k in ("metric_name", "direction", "unit", "train", "select", "test", "parent_test")}
    projection["cost"] = record["compute_cost"]["wall_seconds"]
    projection["objective_weights"] = record.get("objective_weights")
    projection["local_full_score_delta"] = record["metrics"].get("score_delta_vs_same_local_parent")
    projection["mechanism_step3_vs0_gain"] = _step3_vs0_gain(record)
    if "selected_iterations" in record:
        projection["selected_iterations"] = record["selected_iterations"]
        projection["phase_settings"] = record.get("selected_settings", {})
    return digest(projection)


def _step3_vs0_gain(record):
    """Fixed, same-checkpoint K3/K0 diagnostic; never choose the best K post hoc."""
    ablation = record.get("same_weights_step_ablation")
    if not isinstance(ablation, dict):
        return None
    metric = record["metrics"]["metric_name"]
    values = []
    for key in ("0", "3"):
        step = ablation.get(key, {})
        metrics = step.get("metrics", {}) if isinstance(step, dict) else {}
        if record.get("objective_weights") is not None:
            try: value = _weighted_metric(metrics, record["objective_weights"])
            except ValueError: value = None
        else: value = metrics.get(metric) if isinstance(metrics, dict) else None
        if not finite(value):
            return None
        values.append(value)
    sign = 1 if record["metrics"]["direction"] == "lower" else -1
    return sign * (values[0] - values[1])


def default_policy():
    return seal_policy({"exploit_weight": 1.0, "novelty_weight": 0.5, "cost_power": 0.25,
                        "attention_reserve": 0.20, "independent_reserve": 0.15,
                        "stall_patience": 2, "edit_budget": 2})


def seal_policy(values):
    p = {key: values[key] for key in PARAMETERS}
    for key, (lo, hi) in PARAMETERS.items():
        if not finite(p[key]) or not lo <= p[key] <= hi:
            raise ValueError("Invalid policy parameter: " + key)
    for key in ("edit_budget", "stall_patience"):
        if not isinstance(p[key], int):
            raise ValueError("Integer policy parameter required: " + key)
    if p["attention_reserve"] + p["independent_reserve"] > .8:
        raise ValueError("Protected shares cannot consume all budget")
    return {"schema": SCHEMA, "policy_id": "policy_" + digest(p)[:16], **p}


def _context(r):
    m = r["metrics"]
    return (r["parent_id"], r["parent_recipe_hash"], r["protocol_hash"],
            m["metric_name"], m["direction"], m["unit"],
            tuple(sorted(r["expected_splits"])), r.get("evidence_group", r["protocol_hash"]),
            tuple(r.get("objective_weights", [])))


def critic_record(r):
    required = ("experiment_id", "parent_id", "parent_recipe_hash", "protocol_hash", "source_hash",
                "family", "seed", "split", "expected_splits", "status", "protocol_valid",
                "metrics", "compute_cost", "structural_edit", "hypothesis",
                "observed_history_ids", "experiment_order")
    if not isinstance(r, dict):
        return ["record_not_object"]
    errors = ["missing:" + k for k in required if k not in r]
    if errors:
        return errors
    if r["status"] != "completed": errors.append("not_completed")
    if r["protocol_valid"] is not True: errors.append("protocol_not_explicitly_true")
    if r.get("outer_labels_used_for_selection") is True: errors.append("outer_labels_used_for_selection")
    for k in ("experiment_id", "parent_id", "parent_recipe_hash", "protocol_hash", "source_hash", "family"):
        if not isinstance(r[k], str) or not r[k]: errors.append("invalid_string:" + k)
    if not isinstance(r["seed"], int) or isinstance(r["seed"], bool): errors.append("invalid_seed")
    if not isinstance(r["experiment_order"], int) or isinstance(r["experiment_order"], bool): errors.append("invalid_order")
    splits = r["expected_splits"]
    if not isinstance(splits, list) or not splits or any(not isinstance(s, str) for s in splits):
        errors.append("expected_splits_required")
    elif len(set(splits)) != len(splits) or r["split"] not in splits:
        errors.append("invalid_split")
    if not isinstance(r["observed_history_ids"], list) or any(not isinstance(x, str) for x in r["observed_history_ids"]):
        errors.append("invalid_observation_set")
    m = r["metrics"]
    if not isinstance(m, dict):
        errors.append("metrics_not_object")
    else:
        for k in ("train", "select", "test", "parent_test"):
            if not finite(m.get(k)): errors.append("invalid_metric:" + k)
        if m.get("direction") not in ("lower", "higher"): errors.append("invalid_direction")
        if m.get("unit") not in ("fraction", "score_points", "minutes", "tonnes"): errors.append("invalid_unit")
        if not isinstance(m.get("metric_name"), str) or "official" in m.get("metric_name", "").lower():
            errors.append("invalid_or_official_metric")
    cost = r["compute_cost"]
    if not isinstance(cost, dict) or not finite(cost.get("wall_seconds")) or cost["wall_seconds"] < 0:
        errors.append("invalid_compute_cost")
    if "estimated_cost_seconds" in r and (not finite(r["estimated_cost_seconds"]) or r["estimated_cost_seconds"] < 0):
        errors.append("invalid_proposal_cost_estimate")
    if "tags" in r and (not isinstance(r["tags"], list) or any(not isinstance(x, str) for x in r["tags"])):
        errors.append("invalid_tags")
    try: canonical(r)
    except (TypeError, ValueError): errors.append("invalid_json_value")
    return errors


def make_nodes(records):
    """Fold -> complete seed -> discovery node. Invalid and unknown stay separate."""
    unique, excluded, unknown, duplicates = {}, [], [], 0
    conflicts = set()
    for r in records:
        if isinstance(r, dict) and r.get("status") in ("proposed", "queued", "running"):
            unknown.append({"experiment_id": r.get("experiment_id"), "outcome": None})
            continue
        errors = critic_record(r)
        if errors:
            excluded.append({"experiment_id": r.get("experiment_id") if isinstance(r, dict) else None, "reasons": errors})
            continue
        identity = digest((r["experiment_id"], r["source_hash"], _context(r), r["seed"], r["split"]))
        if identity in unique:
            # Exact copies count once; differing records cannot be cherry-picked.
            if canonical(unique[identity]) != canonical(r): conflicts.add(identity)
            else: duplicates += 1
        else: unique[identity] = r
    for key in conflicts:
        excluded.append({"experiment_id": unique[key]["experiment_id"], "reasons": ["conflicting_run_identity"]})
        del unique[key]
    seed_groups = defaultdict(list)
    for r in unique.values():
        seed_groups[(r["experiment_id"], r["source_hash"], _context(r), r["seed"])].append(r)
    seeds, partial = [], []
    for rows in seed_groups.values():
        r = rows[0]
        expected = set(r["expected_splits"])
        if {x["split"] for x in rows} != expected or len(rows) != len(expected):
            partial.append({"experiment_id": r["experiment_id"], "seed": r["seed"], "reason": "incomplete_folds"})
            continue
        metadata = ("family", "structural_edit", "hypothesis", "observed_history_ids", "experiment_order",
                    "recipe_hash", "mechanism_id", "mechanism_parent_experiment")
        if any(len({canonical(x.get(k)) for x in rows}) != 1 for k in metadata):
            excluded.append({"experiment_id": r["experiment_id"], "reasons": ["fold_metadata_conflict"]})
            continue
        sign = 1 if r["metrics"]["direction"] == "lower" else -1
        gains = [sign * (x["metrics"]["parent_test"] - x["metrics"]["test"]) for x in rows]
        seeds.append({"record": r, "gain": statistics.mean(gains), "fold_gains": gains,
                      "score_gains": [x["metrics"].get("score_delta_vs_same_local_parent") for x in rows],
                      "step3_vs0_gains": [_step3_vs0_gain(x) for x in rows],
                      "cost": sum(x["compute_cost"]["wall_seconds"] for x in rows),
                      "parent_metric": statistics.mean(abs(x["metrics"]["parent_test"]) for x in rows),
                      "all_epoch_zero": all(x.get("selected_iterations", x.get("selected_epochs")) == 0 for x in rows),
                      "run_hashes": [local_evidence_hash(x) for x in rows]})
    candidates = defaultdict(list)
    for seed in seeds:
        r = seed["record"]
        candidates[(r["experiment_id"], r["source_hash"], _context(r))].append(seed)
    # A seed confirmation after new feedback has a different visible prefix.
    # Preserve the original discovery and represent the later confirmation as
    # a separate event; neither erase it nor retroactively average its outcome.
    discovery_groups=[]
    for candidate_runs in candidates.values():
        immutable=('experiment_order','mechanism_id','recipe_hash','structural_edit','family','hypothesis')
        if len({canonical([run['record'].get(k) for k in immutable]) for run in candidate_runs})!=1:
            excluded.append({'experiment_id':candidate_runs[0]['record']['experiment_id'],'reasons':['seed_metadata_conflict']})
            continue
        prefixes=defaultdict(list)
        for run in candidate_runs:
            record=run['record']
            key=canonical([record.get(k) for k in ('observed_history_ids','experiment_order','mechanism_id','recipe_hash')])
            prefixes[key].append(run)
        ordered=sorted(prefixes.values(),key=lambda runs:min((s['record'].get('created_at',''),s['record']['seed']) for s in runs))
        for index,runs in enumerate(ordered):
            original=runs[0]['record']['experiment_id']
            identity=original if index==0 else original+'::confirmation_'+digest([s['record']['seed'] for s in runs])[:12]
            discovery_groups.append((identity,runs))
    nodes = []
    for node_id,seed_runs in discovery_groups:
        r = seed_runs[0]["record"]
        gain = statistics.mean(s["gain"] for s in seed_runs)
        parent_m = statistics.mean(s["parent_metric"] for s in seed_runs)
        tags = set(r.get("tags", []))
        name = (r["family"] + " " + r["experiment_id"]).lower()
        attention = "attention" in tags or "attention" in name or "_att" in name
        independent = "independent_origin" in tags or r.get("independent_origin") is True
        mechanism = r.get("mechanism_id") or (r["family"] + ":" + digest(r["structural_edit"])[:12])
        score_gains = [g for s in seed_runs for g in s["score_gains"]]
        score_gain = statistics.mean(score_gains) if all(finite(g) for g in score_gains) else None
        nodes.append({
            "node_id": node_id, "experiment_id": r['experiment_id'], "confirmation_of": r['experiment_id'] if node_id!=r['experiment_id'] else None, "source_hash": r["source_hash"],
            "recipe_hash": r.get("recipe_hash", digest(r["structural_edit"])),
            "context_id": digest(_context(r)), "context": list(_context(r)),
            "objective_weights": r.get("objective_weights"),
            "family": r["family"], "mechanism_id": mechanism,
            "parent_id": r["parent_id"], "mechanism_parent_experiment": r.get("mechanism_parent_experiment"),
            "depends_on": list(r["observed_history_ids"]), "order": r["experiment_order"],
            "is_attention": attention, "independent_origin": independent,
            "seed_count": len(seed_runs), "seed_gains": [s["gain"] for s in seed_runs],
            "fold_gains": [s["fold_gains"] for s in seed_runs],
            "step3_vs0_gains": [g for s in seed_runs for g in s["step3_vs0_gains"] if g is not None],
            "gain": gain, "relative_gain": gain / max(parent_m, 1e-12),
            "score_delta_vs_same_local_parent": score_gain,
            "scheduling_gain": score_gain / 100. if score_gain is not None else gain / max(parent_m, 1e-12),
            "scheduling_gain_scope": "full_local_score_delta_div100" if score_gain is not None else "legacy_objective_relative_gain",
            "seed_sd": statistics.stdev(s["gain"] for s in seed_runs) if len(seed_runs) > 1 else None,
            "cost": sum(s["cost"] for s in seed_runs),
            "estimated_cost": float(r.get("estimated_cost_seconds", 1.0)),
            "outcome": "completed_local_only", "all_epoch_zero": all(s["all_epoch_zero"] for s in seed_runs),
            "hypothesis": r["hypothesis"], "structural_edit": r["structural_edit"],
            "evidence_hash": digest([s["run_hashes"] for s in seed_runs]),
        })
    # Reusing an experiment ID for a different source/context is ambiguous ancestry.
    counts = defaultdict(int)
    for n in nodes: counts[n["node_id"]] += 1
    for n in nodes:
        if counts[n["node_id"]] > 1: excluded.append({"experiment_id": n["node_id"], "reasons": ["ambiguous_node_identity"]})
    nodes = [n for n in nodes if counts[n["node_id"]] == 1]
    return {"nodes": sorted(nodes, key=lambda n: (n["order"], n["node_id"])),
            "excluded": excluded, "partial": partial, "unknown": unknown, "duplicates_ignored": duplicates}


def mechanism_state(nodes, policy):
    groups = defaultdict(list)
    for n in nodes: groups[(n["context_id"], n["mechanism_id"])].append(n)
    result = []
    for (context, mechanism), members in groups.items():
        members.sort(key=lambda n: (n["order"], n["node_id"]))
        tail = 0
        for n in reversed(members):
            if n["gain"] > 0: break
            tail += 1
        last = members[-1]
        fold_gains = [g for seed in last["fold_gains"] for g in seed]
        step_gains = last["step3_vs0_gains"]
        positive_mechanism_signal = bool(step_gains) and statistics.mean(step_gains) > 1e-12
        clearly_failed = (last["seed_count"] >= 1 and len(last["fold_gains"][0]) >= 3
                          and all(g < -1e-12 for g in fold_gains)
                          and not positive_mechanism_signal)
        repeated_negative = last["seed_count"] >= 2 and max(last["seed_gains"]) <= 0
        rejected_recipe = clearly_failed or repeated_negative
        retired = tail >= policy["stall_patience"]
        result.append({"context_id": context, "mechanism_id": mechanism,
                       "node_ids": [n["node_id"] for n in members], "nonpositive_tail": tail,
                       "retire_unchanged_mechanism": retired, "retire_latest_recipe": rejected_recipe,
                       "recipe_decision_basis": ("complete_seed_all_folds_negative_no_positive_mechanism_signal_recorded"
                                                 if clearly_failed else "repeated_negative_seed_means"
                                                 if repeated_negative else "mixed_or_positive_evidence_read_mechanism"),
                       "step3_vs0_mean_gain": statistics.mean(step_gains) if step_gains else None,
                       "step3_vs0_observed_folds": len(step_gains),
                       "positive_mechanism_signal_recorded": positive_mechanism_signal,
                       "additional_seed_required_before_pivot": False,
                       "confirmation_budget_suggested": not rejected_recipe and last["gain"] <= 0,
                       "no_effect_parent_fallback": last["all_epoch_zero"] and last["gain"] == 0,
                       "family_banned": False, "attention_budget_preserved": any(n["is_attention"] for n in members),
                       "required_next_edit": ("change objective/representation; preserve positive same-weight mechanism diagnostic"
                                              if positive_mechanism_signal and (retired or rejected_recipe)
                                              else "change objective/representation/origin" if retired or rejected_recipe
                                              else "read curves before further development")})
    return result


def critic_proposal(proposal, policy, history):
    """Validate an LLM-authored edit; never generate a fixed model recipe list."""
    errors = []
    edits = proposal.get("component_edits", [])
    if not edits or len(edits) > policy["edit_budget"]: errors.append("effective_edit_budget_exceeded_or_missing")
    if proposal.get("protocol_valid") is not True: errors.append("protocol_not_explicitly_true")
    if not proposal.get("hypothesis") or not proposal.get("mechanism_id"): errors.append("hypothesis_and_mechanism_required")
    if proposal.get("official_feedback_as_target") is True: errors.append("official_feedback_forbidden")
    if proposal.get("outer_labels_for_fitting") is True: errors.append("outer_label_leakage")
    hashes = ("source_hash", "recipe_hash", "protocol_hash", "parent_recipe_hash")
    if any(not proposal.get(k) for k in hashes): errors.append("frozen_hashes_required")
    compatible = [n for n in history if n["context"][1] == proposal.get("parent_recipe_hash")
                  and n["context"][2] == proposal.get("protocol_hash")]
    for prior in compatible:
        if proposal.get("recipe_hash") == prior["recipe_hash"] and proposal.get("source_hash") == prior["source_hash"]:
            if proposal.get("purpose") != "seed_confirmation": errors.append("duplicate_effective_recipe")
    if proposal.get("mechanism_id") in {s["mechanism_id"] for s in mechanism_state(compatible, policy) if s["retire_unchanged_mechanism"]}:
        if proposal.get("purpose") != "seed_confirmation": errors.append("retired_mechanism_requires_rewrite")
    return {"accepted": not errors, "errors": sorted(set(errors)), "input_hash": digest(proposal)}


def mutate_policies(incumbent, visible_nodes, seed=261001, count=8):
    """Finite, explicit parameter edits derived ONLY from a visible feedback prefix."""
    incumbent = seal_policy(incumbent)
    if not visible_nodes:
        return [{"policy": incumbent, "edits": {}, "reason": "no_observations", "feedback_ids": []}]
    rng = random.Random(seed ^ int(digest([n["evidence_hash"] for n in visible_nodes])[:8], 16))
    recent = visible_nodes[-min(8, len(visible_nodes)):]
    failure_share = statistics.mean(n["gain"] <= 0 for n in recent)
    states = mechanism_state(visible_nodes, incumbent)
    stalled = any(s["retire_unchanged_mechanism"] or s["retire_latest_recipe"] for s in states)
    targets = {
        "novelty_weight": min(2., incumbent["novelty_weight"] + (.35 if failure_share >= .5 else -.15)),
        "exploit_weight": max(0., incumbent["exploit_weight"] + (-.25 if failure_share >= .5 else .25)),
        "cost_power": min(1., incumbent["cost_power"] + .20),
        "independent_reserve": min(.40, incumbent["independent_reserve"] + (.10 if stalled else .05)),
        "attention_reserve": max(.15, incumbent["attention_reserve"] + rng.choice([-.05, .05])),
        "edit_budget": min(3, incumbent["edit_budget"] + 1) if stalled else max(1, incumbent["edit_budget"] - 1),
        "stall_patience": 2 if failure_share >= .5 else 3,
    }
    keys = list(targets)
    candidates = [{"policy": incumbent, "edits": {}, "reason": "incumbent_control", "feedback_ids": [n["node_id"] for n in visible_nodes]}]
    seen = {incumbent["policy_id"]}
    for attempt in range(max(count * 5, 1)):
        if len(candidates) >= count + 1: break
        nedit = 1 if attempt < len(keys) else rng.randint(1, incumbent["edit_budget"])
        chosen = [keys[attempt]] if attempt < len(keys) else rng.sample(keys, min(nedit, len(keys)))
        values = dict(incumbent)
        edits = {}
        for key in chosen:
            value = targets[key]
            if isinstance(value, float): value = round(value, 6)
            if value != values[key]: edits[key] = {"from": values[key], "to": value}; values[key] = value
        try: candidate = seal_policy(values)
        except ValueError: continue
        if candidate["policy_id"] in seen: continue
        seen.add(candidate["policy_id"])
        candidates.append({"policy": candidate, "edits": edits,
                           "reason": "visible_failure_or_yield_and_cost_feedback",
                           "feedback_ids": [n["node_id"] for n in visible_nodes],
                           "visible_failure_share": failure_share, "visible_stall": stalled})
    return candidates


def replay(policy, nodes, initial_visible=(), budget_seconds=None):
    """Replay a fixed policy with feedback revealed after each selected node."""
    policy = seal_policy(policy)
    visible = {n["node_id"]: n for n in initial_visible}
    pending = [n for n in nodes if n["node_id"] not in visible]
    all_ids = set(visible) | {n["node_id"] for n in pending}
    budget = sum(n["cost"] for n in pending) if budget_seconds is None else float(budget_seconds)
    if budget < 0 or not math.isfinite(budget): raise ValueError("Invalid replay budget")
    spent, attention_cost, independent_cost = 0., 0., 0.
    trace, best_by_context, area = [], {}, 0.
    for n in visible.values(): best_by_context[n["context_id"]] = max(best_by_context.get(n["context_id"], -math.inf), n["relative_gain"])
    while pending:
        states = mechanism_state(list(visible.values()), policy)
        retired = {(x["context_id"], x["mechanism_id"]) for x in states if x["retire_unchanged_mechanism"]}
        eligible = []
        for n in pending:
            dependencies = set(n["depends_on"])
            if n["mechanism_parent_experiment"]: dependencies.add(n["mechanism_parent_experiment"])
            if n["parent_id"] in all_ids: dependencies.add(n["parent_id"])
            if dependencies <= visible.keys() and spent + n["cost"] <= budget + 1e-8 and (n["context_id"], n["mechanism_id"]) not in retired:
                eligible.append(n)
        if not eligible: break
        attention = [n for n in eligible if n["is_attention"]]
        independent = [n for n in eligible if n["independent_origin"]]
        if attention and attention_cost < budget * policy["attention_reserve"]:
            pool, reason = attention, "attention_protected_allocation"
        elif independent and independent_cost < budget * policy["independent_reserve"]:
            pool, reason = independent, "independent_origin_protected_allocation"
        else: pool, reason = eligible, "visible_feedback_priority"
        def priority(n):
            compatible = [v for v in visible.values() if v["context_id"] == n["context_id"] and v["family"] == n["family"]]
            repeats = sum(v["context_id"] == n["context_id"] and v["mechanism_id"] == n["mechanism_id"] for v in visible.values())
            signed_yield = statistics.mean(v["scheduling_gain"] for v in compatible) if compatible else 0.
            utility = (policy["exploit_weight"] * math.tanh(20 * signed_yield)
                       + policy["novelty_weight"] / (1 + repeats))
            # Estimate belongs to the proposal; never inspect its eventual metric.
            utility -= policy["cost_power"] * math.log1p(max(0., n["estimated_cost"]))
            return (-utility, n["order"], n["node_id"])
        chosen = min(pool, key=priority)
        before = sorted(visible)
        area += (statistics.mean(best_by_context.values()) if best_by_context else 0.) * chosen["cost"]
        spent += chosen["cost"]
        attention_cost += chosen["cost"] if chosen["is_attention"] else 0.
        independent_cost += chosen["cost"] if chosen["independent_origin"] else 0.
        best_by_context[chosen["context_id"]] = max(best_by_context.get(chosen["context_id"], -math.inf), chosen["relative_gain"])
        visible[chosen["node_id"]] = chosen
        pending.remove(chosen)
        trace.append({"node_id": chosen["node_id"], "visible_before": before, "decision": reason,
                      "revealed_local_gain": chosen["gain"], "context_id": chosen["context_id"],
                      "revealed_full_local_score_delta": chosen["score_delta_vs_same_local_parent"],
                      "cost": chosen["cost"], "cumulative_cost": spent})
    return {"policy_id": policy["policy_id"], "trace": trace, "consumed_work_seconds": spent,
            "budget_work_seconds": budget, "signed_discovery_area": area / max(budget, 1e-12),
            "context_best_relative_gain": best_by_context,
            "visited_mechanisms": len({visible[t["node_id"]]["mechanism_id"] for t in trace}),
            "positive_discoveries": sum(t["revealed_local_gain"] > 0 for t in trace),
            "unvisited": [{"node_id": n["node_id"], "outcome_in_this_replay": None} for n in pending],
            "unknown_branch_forecast": None,
            "limits": "Observed-node serial work replay; actual recorded costs limit budget but scheduling priorities use proposal estimates and revealed past outcomes only. No new branch outcome or parallel elapsed time is simulated."}


def rank_pending(paths, deployed_policy_json, records):
    """Return executable frozen job Paths ordered by the deployed mutable policy.

    This is the live deployment counterpart of replay. No pending outcome is
    inspected or forecast. Unknown prerequisites/retired unchanged mechanisms
    stay queued on disk but are omitted from the executable list. Ranking does
    not enforce hardware concurrency; that remains the runner's responsibility.
    """
    paths = [Path(p) for p in paths]
    if not paths:
        return []
    root = paths[0].parent.parent if paths[0].parent.name == "jobs" else None
    records = [project_record(r, root) for r in records]
    if isinstance(deployed_policy_json, (str, Path)):
        deployed_policy_json = json.loads(Path(deployed_policy_json).read_text(encoding="utf-8"))
    policy = seal_policy(deployed_policy_json.get("deployed_policy", deployed_policy_json))
    nodes = make_nodes(records)["nodes"]
    observed = {n["node_id"] for n in nodes}
    retired = {(s["context_id"], s["mechanism_id"]) for s in mechanism_state(nodes, policy)
               if s["retire_unchanged_mechanism"]}
    jobs = []
    for path in paths:
        path = Path(path)
        job = json.loads(path.read_text(encoding="utf-8"))
        dependencies = set(job.get("observed_history_ids", []))
        if job.get("mechanism_parent_experiment"):
            dependencies.add(job["mechanism_parent_experiment"])
        if not dependencies <= observed:
            continue
        context_nodes = [n for n in nodes if n["context"][0] == job.get("parent_id")
                         and n["context"][1] == job.get("parent_recipe_hash")
                         and n["context"][2] == job.get("protocol_hash")]
        job_weights = job.get("config", {}).get("task_weights", job.get("task_weights"))
        if job_weights is not None:
            try: job_weights = _weights(job_weights)
            except ValueError: continue
            context_nodes = [n for n in context_nodes if n.get("objective_weights") == job_weights]
        requested_metric = job.get("metric_name", job.get("selection_metric"))
        if requested_metric:
            context_nodes = [n for n in context_nodes if n["context"][3] == requested_metric]
        family = str(job.get("family", job.get("config", {}).get("family", "unspecified")))
        mechanism = job.get("mechanism_id") or (family + ":" + digest(job.get("structural_edit", ""))[:12])
        if job.get("purpose") != "seed_confirmation" and any((n["context_id"], mechanism) in retired for n in context_nodes):
            continue
        family_nodes = [n for n in context_nodes if n["family"] == family]
        # Ambiguous target units/context cannot silently be flattened.
        if len({tuple(n["context"][3:6]) for n in family_nodes}) > 1:
            family_nodes = []
        name = (family + " " + job.get("experiment_id", "")).lower()
        tags = set(job.get("tags", []))
        cost = job.get("estimated_cost_seconds", job.get("config", {}).get("estimated_cost_seconds", 1.0))
        if not finite(cost) or cost <= 0: cost = 1.0
        jobs.append({"path": path, "node_id": job.get("experiment_id", path.stem),
                     "order": job.get("experiment_order", 0), "family": family, "mechanism": mechanism,
                     "is_attention": "attention" in tags or "attention" in name or "_att" in name,
                     "independent": "independent_origin" in tags or job.get("independent_origin") is True,
                     "estimate": float(cost),
                     "yield": statistics.mean(n["scheduling_gain"] for n in family_nodes) if family_nodes else 0.,
                     "repeats": sum(n["mechanism_id"] == mechanism for n in context_nodes)})
    spent = sum(n["cost"] for n in nodes)
    attention_cost = sum(n["cost"] for n in nodes if n["is_attention"])
    independent_cost = sum(n["cost"] for n in nodes if n["independent_origin"])
    budget = spent + sum(j["estimate"] for j in jobs)
    allocated = defaultdict(int)
    ranked = []
    while jobs:
        attention = [j for j in jobs if j["is_attention"]]
        independent = [j for j in jobs if j["independent"]]
        if attention and attention_cost < policy["attention_reserve"] * budget:
            pool = attention
        elif independent and independent_cost < policy["independent_reserve"] * budget:
            pool = independent
        else: pool = jobs
        def priority(j):
            value = (policy["exploit_weight"] * math.tanh(20 * j["yield"])
                     + policy["novelty_weight"] / (1 + j["repeats"] + allocated[j["mechanism"]])
                     - policy["cost_power"] * math.log1p(j["estimate"]))
            return (-value, j["order"], j["node_id"], str(j["path"]))
        chosen = min(pool, key=priority)
        ranked.append(chosen["path"])
        allocated[chosen["mechanism"]] += 1
        attention_cost += chosen["estimate"] if chosen["is_attention"] else 0.
        independent_cost += chosen["estimate"] if chosen["independent"] else 0.
        jobs.remove(chosen)
    return ranked


def evolve(records, incumbent=None, budget_seconds=None, seed=261001, edit_history=None):
    incumbent = seal_policy(incumbent or default_policy())
    ledger = make_nodes(records)
    nodes = ledger["nodes"]
    cut = max(1, len(nodes) // 2) if len(nodes) >= 2 else len(nodes)
    prefix, suffix = nodes[:cut], nodes[cut:]
    # Candidate generation never receives suffix outcomes. This matters more
    # than merely hiding a node's score inside the selection priority function.
    mutations = mutate_policies(incumbent, prefix, seed=seed) if suffix else [{"policy": incumbent, "edits": {}, "reason": "insufficient_prefix_and_suffix", "feedback_ids": [n["node_id"] for n in prefix]}]
    total_suffix_cost = sum(n["cost"] for n in suffix)
    budgets = [float(budget_seconds)] if budget_seconds is not None else [total_suffix_cost * q for q in (.25, .5, .75)]
    comparisons = []
    for candidate in mutations:
        trials = [replay(candidate["policy"], suffix, prefix, budget) for budget in budgets]
        # Compare metrics only inside contexts, then average dimensionless
        # relative gains. This is a scheduling diagnostic, not pooled WMAPE.
        utility = statistics.mean(t["signed_discovery_area"] for t in trials) if trials else 0.
        comparisons.append({"policy_id": candidate["policy"]["policy_id"], "utility": utility,
                            "trials": trials, "edit_count": len(candidate["edits"])})
    # Ties retain incumbent: novelty alone is not fabricated efficacy.
    sufficient_policy_evidence = len(suffix) >= 2 and all(n["seed_count"] >= 2 for n in suffix)
    best = (max(range(len(comparisons)), key=lambda i: (comparisons[i]["utility"], -comparisons[i]["edit_count"]))
            if sufficient_policy_evidence else 0)
    chosen = mutations[best]
    deployment = chosen["policy"]
    causal = {"event": "policy_selected_after_real_feedback", "incumbent_policy_id": incumbent["policy_id"],
              "selected_policy_id": deployment["policy_id"], "actual_parameter_edits": chosen["edits"],
              "generation_visible_prefix": [n["node_id"] for n in prefix],
              "comparison_suffix": [n["node_id"] for n in suffix],
              "ledger_hash": digest(nodes), "generation_prefix_hash": digest(prefix),
              "deployment_for_future_unobserved_runs": True,
              "prospective_efficiency_improvement": None,
              "prior_edit_events": len(edit_history or []),
              "policy_selection_evidence_sufficient": sufficient_policy_evidence,
              "single_seed_nodes_are_exploratory": True,
              "selection_scope": "retrospective within this recorded reused-data tree; not independent-world or causal superiority proof"}
    states = mechanism_state(nodes, deployment)
    return {"schema": SCHEMA, "deployed_policy": deployment, "policy_candidates": mutations,
            "replay_comparison": comparisons, "critic": {k:v for k,v in ledger.items() if k != "nodes"},
            "discovery_nodes": nodes, "mechanism_state": states, "mutation_audit": causal,
            "feedback_projections": [r["feedback_projection"] for r in records
                                     if isinstance(r, dict) and "feedback_projection" in r],
            "next_hypothesis_requirements": [
                {"mechanism_id": x["mechanism_id"], "context_id": x["context_id"],
                 "requirement": x["required_next_edit"], "family_banned": False,
                 "evidence_nodes": x["node_ids"]}
                for x in states if x["retire_unchanged_mechanism"] or x["retire_latest_recipe"]],
            "needs_Codex_new_hypothesis": True,
            "deployment_status": "retrospective_replay_selected" if sufficient_policy_evidence else "incumbent_retained_insufficient_policy_evidence",
            "unknown_new_model_outcomes": None, "official_scores_used": False,
            "independent_world_validation": "evidence_insufficient; seeds/folds on reused rows are not independent worlds",
            "model_edit_contract": "Codex must read feedback/curves and write a new falsifiable mechanism with component_edits within deployed edit_budget. This program changes search policy, not model code."}


def update(root):
    root = Path(root).resolve()
    records = _load_records(root)
    def read(name, default):
        p = root / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default
    previous = read("exploration_feedback.json", {})
    record_hash = digest({'records':records,'policy_engine_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    if previous.get("input_record_hash") == record_hash:
        return {**previous, "unchanged_no_new_records": True}
    incumbent = read("deployed_policy.json", default_policy())
    hp = root / "policy_history.jsonl"
    history = [json.loads(line) for line in hp.read_text(encoding="utf-8").splitlines() if line.strip()] if hp.exists() else []
    result = evolve(records, incumbent, edit_history=history)
    result["input_record_hash"] = record_hash
    result["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    for name, value in (("exploration_feedback.json", result), ("deployed_policy.json", result["deployed_policy"])):
        path = root / name
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(path)
    with hp.open("a", encoding="utf-8") as stream:
        stream.write(canonical({**result["mutation_audit"], "generated_at_utc": result["generated_at_utc"]}) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["update"])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    result = update(args.root)
    print(json.dumps({"policy": result["deployed_policy"]["policy_id"],
                      "completed_nodes": len(result["discovery_nodes"]),
                      "unknown_nodes": len(result["critic"]["unknown"]),
                      "unchanged": result.get("unchanged_no_new_records", False)}, ensure_ascii=False))
