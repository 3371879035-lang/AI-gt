"""Pure review of chronologically supplied, realized development experiments.

The evidence-group fingerprint must bind baseline and fold identity. A mapping
may additionally specify explicit baseline/fold_group fields. This emits advice,
never candidates, RL actions, stopping commands, or invented outcomes.
"""
import hashlib
import json
import math
from collections import Counter
from statistics import mean


def analyze_development(records, evidence_group, stall_trials=3, min_delta=0.0):
    if isinstance(stall_trials, bool) or not isinstance(stall_trials, int) or stall_trials < 1:
        raise ValueError("stall_trials must be a positive integer")
    if isinstance(min_delta, bool) or not math.isfinite(min_delta) or min_delta < 0:
        raise ValueError("min_delta must be finite and nonnegative")
    expected = dict(evidence_group) if isinstance(evidence_group, dict) else {"evidence_group": evidence_group}
    if not expected.get("evidence_group") or set(expected) - {"evidence_group", "baseline", "fold_group"}:
        raise ValueError("Specify the evidence group and optional baseline/fold_group identity")
    excluded, groups, aliases = Counter(), {}, {}
    included = duplicates = conflicts = 0
    for record in records:
        if record.get("split_role") != "development":
            excluded["not_development"] += 1
            continue
        if any(record.get(k) != v for k, v in expected.items()):
            excluded["different_evidence_context"] += 1
            continue
        recipe = record.get("recipe")
        if isinstance(recipe, dict):
            recipe = {k: v for k, v in recipe.items() if k not in ("seed", "random_seed", "random_state")}
            key = hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        else:
            key = record.get("recipe_fingerprint") or record.get("fingerprint")
        if not key:
            excluded["missing_recipe_identity"] += 1
            continue
        branch = record.get("branch_id") or record.get("lineage_id") or "unassigned"
        if key in groups and groups[key]["branch_id"] != branch:
            excluded["recipe_branch_conflict"] += 1
            continue
        group = groups.setdefault(key, {"recipe_key": key, "branch_id": branch, "ids": [], "parents": [], "seed_scores": {}})
        ident = record.get("id") or record.get("program_id")
        if ident is not None:
            if ident in aliases and aliases[ident] != key:
                raise ValueError("One record ID names different recipes")
            aliases[ident] = key
            if ident not in group["ids"]:
                group["ids"].append(ident)
        parent = record.get("parent_id")
        if parent is not None and parent not in group["parents"]:
            group["parents"].append(parent)
        value = record.get("signed_delta_score")
        score = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None
        seed = str(record.get("seed", "unspecified"))
        if seed in group["seed_scores"]:
            duplicates += 1
            previous = group["seed_scores"][seed]
            conflicts += int(previous is not None and score is not None and previous != score)
            if previous is not None and score is None:
                score = previous
        group["seed_scores"][seed] = score  # Latest known observation, never an extra modification.
        included += 1
    for group in groups.values():
        values = [v for v in group["seed_scores"].values() if v is not None]
        group["signed_score"] = mean(values) if values else None
        group["scored_seed_count"] = len(values)
    branches = {}
    for key, group in groups.items():
        group["parent_deltas"] = []
        for parent in group.pop("parents"):
            pg = groups.get(aliases.get(parent, parent))
            delta = None if pg is None or pg["signed_score"] is None or group["signed_score"] is None else group["signed_score"] - pg["signed_score"]
            group["parent_deltas"].append({"parent_id": parent, "signed_delta": delta})
        branch = branches.setdefault(group["branch_id"], {"branch_id": group["branch_id"], "best_signed_score": None,
            "best_recipe_key": None, "stalled_recipe_count": 0, "unique_scored_recipes": 0, "recent_scored_recipe_keys": []})
        score = group["signed_score"]
        if score is None:
            continue
        branch["unique_scored_recipes"] += 1
        branch["recent_scored_recipe_keys"] = (branch["recent_scored_recipe_keys"] + [key])[-stall_trials:]
        best = branch["best_signed_score"]
        improved = best is None or score > best + min_delta
        branch["stalled_recipe_count"] = 0 if improved else branch["stalled_recipe_count"] + 1
        if best is None or score > best:
            branch.update(best_signed_score=score, best_recipe_key=key)
    for branch in branches.values():
        branch.update(recommendation="redirect_structure" if branch["stalled_recipe_count"] >= stall_trials else "review_or_continue",
                      automatic_family_stop=False)
    return {"evidence_context": expected, "included_records": included, "excluded_records": dict(excluded),
            "duplicate_seed_records": duplicates, "conflicting_seed_records": conflicts,
            "recipes": list(groups.values()), "branches": list(branches.values()),
            "rule": "Signed seed means; unique recipes in first-occurrence order; unknowns do not count as stalled trials",
            "decision_owner": "research_agent", "rl_enabled": False}
