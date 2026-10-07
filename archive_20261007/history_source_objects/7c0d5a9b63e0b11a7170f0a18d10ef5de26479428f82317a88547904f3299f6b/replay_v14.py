"""World-isolated Dream-RSI-style replay for strict V14.

Only realized V12 candidate rows are replayable.  The replay controller never
assigns a score to an absent action and never opens query/outer labels.  Policy
selection is leave-one-world-out over complete recorded inner histories; online
V14 uses the chosen policy one segment at a time and records selected transitions.
"""
from __future__ import annotations
import argparse, hashlib, json, math
from pathlib import Path
from typing import Any

POLICIES = ("rank_greedy", "dual_worst", "balanced", "novelty_recovery", "cost_aware")

def canon(x: Any) -> str:
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

def digest(x: Any) -> str:
    return hashlib.sha256(canon(x).encode("utf-8")).hexdigest()

def spec_id(spec: dict[str, Any]) -> str:
    return digest(spec)

def op_signature(spec: dict[str, Any]) -> str:
    nodes = tuple((str(n.get("op")), tuple(n.get("parents", []))) for n in spec.get("nodes", []))
    head = spec.get("head", {})
    return digest({"nodes": nodes, "head": head})

def structural_cost(spec: dict[str, Any]) -> float:
    nodes = len(spec.get("nodes", [])); head = spec.get("head", {})
    return float(nodes) + 0.25 * float(head.get("depth", 1)) + 0.01 * float(head.get("width", 32))

def load_worlds(history_root: Path) -> dict[str, list[dict[str, Any]]]:
    worlds: dict[str, list[dict[str, Any]]] = {}
    runs = history_root / "runs"
    for world_dir in sorted(p for p in runs.glob("dev*") if p.is_dir()):
        segs = []
        for path in sorted(world_dir.glob("segment_*.json")):
            d = json.loads(path.read_text(encoding="utf-8"))
            rows = d.get("observations")
            if not isinstance(rows, list) or not rows:
                raise ValueError(f"missing observations: {path}")
            clean = []
            for row in rows:
                if row.get("world_id") not in (world_dir.name, f"local_{world_dir.name}"):
                    raise ValueError(f"world mismatch: {path}")
                if row.get("completed_inner_folds") != 3 or row.get("oof_complete") is not True:
                    raise ValueError(f"incomplete OOF row: {path}")
                g = row.get("mean_gain")
                if not isinstance(g, list) or len(g) != 2 or not all(math.isfinite(float(v)) for v in g):
                    raise ValueError(f"invalid gain: {path}")
                spec = row.get("spec")
                if not isinstance(spec, dict):
                    raise ValueError(f"missing spec: {path}")
                clean.append({
                    "action_id": spec_id(spec), "spec": spec,
                    "mean_gain": [float(g[0]), float(g[1])],
                    "utility": float(row["utility"]),
                    "fold_scores": row.get("fold_scores", []),
                    "structural_cost": structural_cost(spec),
                    "op_signature": op_signature(spec),
                    "source_segment": str(path),
                })
            segs.append({"world_id": world_dir.name, "segment": int(d.get("segment", len(segs))),
                         "source_segment": str(path), "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "state_before_hash": None, "actions": clean})
        if not segs:
            raise ValueError(f"no segments under {world_dir}")
        worlds[world_dir.name] = segs
    if not worlds:
        raise ValueError(f"no dev worlds under {runs}")
    return worlds

def initial_state(world_id: str) -> dict[str, Any]:
    return {"world_id": world_id, "step": 0, "selected_action_ids": [], "seen_ops": [],
            "last_gain": None, "last_utility": None, "cumulative_cost": 0.0, "state_hash": None}

def state_hash(state: dict[str, Any]) -> str:
    return digest({k: v for k, v in state.items() if k != "state_hash"})

def update_state(state: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    state = dict(state)
    state["selected_action_ids"] = list(state["selected_action_ids"]) + [row["action_id"]]
    state["seen_ops"] = sorted(set(state["seen_ops"]) | {row["op_signature"]})
    state["last_gain"] = list(row["mean_gain"]); state["last_utility"] = row["utility"]
    state["cumulative_cost"] = float(state["cumulative_cost"] + row["structural_cost"])
    state["step"] = int(state["step"] + 1); state["state_hash"] = state_hash(state)
    return state

def select_action(rows: list[dict[str, Any]], policy: str, state: dict[str, Any]) -> dict[str, Any]:
    """Select one recorded row; never score an action absent from ``rows``."""
    if not rows:
        raise ValueError("cannot select from an empty recorded action set")
    return max(rows, key=lambda row: (policy_value(policy, row, state), row["action_id"]))

def transition(state: dict[str, Any], chosen: dict[str, Any], source_segment: str,
               source_sha256: str, available_action_ids: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    before = state_hash(state)
    after = update_state(state, chosen)
    record = {
        "previous_state_hash": before,
        "new_state_hash": after["state_hash"],
        "selected_action_id": chosen["action_id"],
        "available_action_ids": list(available_action_ids),
        "source_segment": source_segment,
        "source_sha256": source_sha256,
        "unknown_actions": [],
        "revealed_after_choice": True,
    }
    return after, record

def policy_value(policy: str, row: dict[str, Any], state: dict[str, Any]) -> float:
    g0, g1 = row["mean_gain"]; worst = min(g0, g1); mean = (g0 + g1) / 2.0
    if policy == "rank_greedy": return row["utility"]
    if policy == "dual_worst": return worst
    if policy == "balanced": return worst + 0.25 * mean
    if policy == "cost_aware": return worst - 1e-5 * row["structural_cost"]
    if policy == "novelty_recovery":
        prior = min(state["last_gain"]) if state.get("last_gain") is not None else 0.0
        novel = 1.0 if row["op_signature"] not in set(state["seen_ops"]) else 0.0
        # Exploration bonus applies after a negative previous transition only.
        return row["utility"] + (1e-3 * novel if prior < 0 else 0.0)
    raise KeyError(policy)

def replay_world(world_id: str, segments: list[dict[str, Any]], policy: str) -> dict[str, Any]:
    state = initial_state(world_id); steps = []
    for seg in sorted(segments, key=lambda x: x["segment"]):
        before = state_hash(state)
        if seg["state_before_hash"] not in (None, before):
            return {"world_id": world_id, "policy": policy, "status": "UNKNOWN_STATE_PATH", "steps": steps}
        # Selection is restricted to actions that exist in this recorded segment.
        chosen = select_action(seg["actions"], policy, state)
        state, tr = transition(state, chosen, seg["source_segment"], seg["source_sha256"],
                               [r["action_id"] for r in seg["actions"]])
        steps.append({"world_id": world_id, "segment": seg["segment"], "source_segment": seg["source_segment"],
                      "source_sha256": seg["source_sha256"], "available_action_ids": [r["action_id"] for r in seg["actions"]],
                      "selected_action_id": chosen["action_id"], "selected_gain": chosen["mean_gain"],
                      "selected_utility": chosen["utility"], "selected_cost": chosen["structural_cost"],
                      **tr})
    gains = [s["selected_gain"] for s in steps]
    return {"world_id": world_id, "policy": policy, "status": "REPLAYED_REALIZED_ACTIONS", "steps": steps,
            "state": state, "mean_gain": [sum(g[0] for g in gains) / len(gains), sum(g[1] for g in gains) / len(gains)],
            "worst_gain": [min(g[0] for g in gains), min(g[1] for g in gains)],
            "dual_positive_count": sum(int(g[0] > 0 and g[1] > 0) for g in gains)}

def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    good = [r for r in records if r.get("status") == "REPLAYED_REALIZED_ACTIONS"]
    if not good: return {"world_count": 0, "mean_gain": [None, None], "worst_gain": [None, None], "dual_positive_count": 0}
    return {"world_count": len(good), "mean_gain": [sum(r["mean_gain"][i] for r in good) / len(good) for i in (0, 1)],
            "worst_gain": [min(r["worst_gain"][i] for r in good) for i in (0, 1)],
            "dual_positive_count": sum(r["dual_positive_count"] for r in good)}

def select_loo(worlds: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    names = sorted(worlds); loo = []
    for holdout in names:
        train_scores = {}
        for policy in POLICIES:
            train_scores[policy] = aggregate([replay_world(w, worlds[w], policy) for w in names if w != holdout])
        winner = max(POLICIES, key=lambda p: (train_scores[p]["worst_gain"][0] if train_scores[p]["world_count"] else -1e9,
                                               train_scores[p]["worst_gain"][1] if train_scores[p]["world_count"] else -1e9,
                                               train_scores[p]["mean_gain"][0] if train_scores[p]["world_count"] else -1e9))
        heldout = replay_world(holdout, worlds[holdout], winner)
        loo.append({"holdout_world": holdout, "train_scores": train_scores, "selected_policy": winner, "heldout": heldout})
    counts = {p: sum(int(x["selected_policy"] == p) for x in loo) for p in POLICIES}
    final = max(POLICIES, key=lambda p: (counts[p], -POLICIES.index(p)))
    all_scores = {p: aggregate([replay_world(w, worlds[w], p) for w in names]) for p in POLICIES}
    return {"schema": "dream_rsi_replay_policy_selection_v14", "status": "COMPLETED_LOO_INNER_REPLAY",
            "selected_policy": final, "worlds": names, "loo": loo, "all_policy_scores": all_scores,
            "selection_uses_outer_labels": False, "query_labels_loaded": False, "unknown_actions_fabricated": False,
            "cross_world_rewards_mixed": False, "stateful_replay": True,
            "source_history": str((Path(__file__).resolve().parent.parent / "strict_program_dream_v12" / "runs")),
            "next_real_schedule_required": True,
            "history_context_binding": "V12_SEGMENT_ONLY_NO_REPLAY_STATE_HASH",
            "context_alternative_paths_unknown": True,
            "candidate_actions_reordered_only": True}

def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--history-root", required=True); ap.add_argument("--output", required=True)
    a = ap.parse_args(); worlds = load_worlds(Path(a.history_root)); out = select_loo(worlds)
    p = Path(a.output); p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"); print(json.dumps({"status": out["status"], "selected_policy": out["selected_policy"], "worlds": out["worlds"]}, ensure_ascii=False, indent=2))

if __name__ == "__main__": main()
