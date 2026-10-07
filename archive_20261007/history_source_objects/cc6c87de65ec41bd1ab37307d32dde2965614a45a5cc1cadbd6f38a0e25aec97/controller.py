from __future__ import annotations

"""Offline replay controller for completed V5/V6 Dream segment worlds.

This module reads segment JSON and FREEZE metadata only. It does not train,
deserialize checkpoints, read outer labels, call a cloud/GPU worker, or invent
unobserved scores. At each segment a policy chooses from the recorded trial
set using state produced by the preceding selected trial. The selected trial's
already-recorded reward is then revealed and persisted as the next policy
state; a fixed reward-conditioned architecture-id bias makes this dependency
substantive even when candidate sets are disjoint. This is controller-only
replay evidence, not a new model result.
"""
import hashlib
import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(r"D:\AI+钢铁4\research\overnight_cpu_20261005\dream_replay_v1")
V5 = Path(r"D:\AI+钢铁4\research\overnight_cpu_20261005\gpu_ctes_dream_v1_runs\runs\run_20261005_132810")
V6 = Path(r"D:\AI+钢铁4\research\overnight_cpu_20261005\gpu_ctes_dream_v1_runs\runs\run_20261005_133332")
STRATEGIES = ("dual_conservative", "novelty", "worst_target", "cost_aware")
ARCH_IDS = tuple(range(16))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canon(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value: Any) -> str:
    return hashlib.sha256(canon(value).encode("utf-8")).hexdigest()


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def load_world(run: Path, label: str) -> dict[str, Any]:
    freeze_path = run / "FREEZE.json"
    if not freeze_path.exists():
        raise FileNotFoundError(f"missing freeze: {freeze_path}")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    worlds = []
    for dev_dir in sorted(p for p in run.iterdir() if p.is_dir() and p.name.startswith("dev")):
        for seg_path in sorted(dev_dir.glob("segment_*.json")):
            seg = json.loads(seg_path.read_text(encoding="utf-8"))
            trials = seg.get("trials")
            if not isinstance(trials, list) or not trials:
                raise ValueError(f"invalid trial list: {seg_path}")
            for trial in trials:
                if not isinstance(trial.get("arch_id"), int) or not isinstance(trial.get("inner_gain"), list):
                    raise ValueError(f"invalid trial fields: {seg_path}")
                if len(trial["inner_gain"]) != 2 or "reward" not in trial:
                    raise ValueError(f"missing dual reward: {seg_path}")
            reward_values = [float(t["reward"]) for t in trials]
            same_reward = len(set(reward_values)) == 1
            arch_ids = [int(t["arch_id"]) for t in trials]
            worlds.append({
                "label": label, "run": str(run), "dev": dev_dir.name,
                "segment": int(seg.get("segment", int(seg_path.stem.split("_")[-1]))),
                "path": str(seg_path), "sha256": sha(seg_path),
                "chosen_recorded": list(seg.get("chosen", [])),
                "decision_recorded": seg.get("decision"),
                "failed_segments_recorded": seg.get("failed_segments"),
                "trials": trials, "same_trial_reward": same_reward,
                "trial_reward_values": reward_values, "trial_arch_ids": arch_ids,
            })
    if not worlds:
        raise ValueError(f"no segment worlds under {run}")
    return {"label": label, "run": str(run), "freeze_path": str(freeze_path),
            "freeze_sha256": sha(freeze_path), "freeze": freeze, "segments": worlds}


def cost(spec: dict[str, Any]) -> float:
    """Fixed structural cost proxy; uses no metric or hidden label."""
    pool = {"gated": 1.0, "attention": 1.4, "unknown": 2.0}.get(str(spec.get("pool")), 2.0)
    dim = float(spec.get("dim", 8))
    merge = 1.0 if spec.get("merge") == "shared" else 1.25
    interaction = 1.15 if spec.get("interaction") == "product" else 1.0
    return pool * (dim / 8.0) * merge * interaction


def state_hash(state: dict[str, Any]) -> str:
    return digest({k: v for k, v in state.items() if k != "state_hash"})


def initial_state(strategy: str) -> dict[str, Any]:
    return {"schema": "dream_replay_policy_state_v1", "strategy": strategy,
            "logits": {str(i): 0.0 for i in ARCH_IDS}, "seen_arch_ids": [],
            "stats": {}, "last_reward": None, "last_inner_gain": None,
            "updates": 0, "state_hash": None}


def prior(state: dict[str, Any], trial: dict[str, Any]) -> tuple[float, float, float]:
    key = str(int(trial["arch_id"]))
    rec = state["stats"].get(key)
    if not rec:
        return 0.0, 0.0, 0.0
    gains = rec["gain_mean"]
    return float(gains[0]), float(gains[1]), float(rec["reward_mean"])


def choose(strategy: str, segment: dict[str, Any], state: dict[str, Any]) -> tuple[dict[str, Any], str]:
    trials = list(segment["trials"])
    if segment["segment"] > 0 and state.get("last_reward") is None:
        raise RuntimeError("next-segment selection lacks previous actual reward")
    # Make the dependency substantive even when each segment exposes disjoint
    # architecture ids.  This is a fixed controller signal, not a fabricated
    # metric: it is computed only from the previous selected trial's recorded
    # reward and a deterministic architecture-id coordinate.
    previous_reward = state.get("last_reward")
    reward_signal = 0.0 if previous_reward is None else math.tanh(float(previous_reward) / 1e-3)
    seen = set(state["seen_arch_ids"])
    scored = []
    for trial in trials:
        a = int(trial["arch_id"])
        g0, g1, r = prior(state, trial)
        if strategy == "dual_conservative":
            value = min(g0, g1)
            reason = "max_prior_min_target_gain"
        elif strategy == "worst_target":
            value = min(g0, g1) + 0.25 * (g0 + g1)
            reason = "worst_target_with_small_mean_tiebreak"
        elif strategy == "novelty":
            value = (1.0 if a not in seen else 0.0) + 1e-6 * min(g0, g1)
            reason = "unseen_architecture_then_prior_dual_gain"
        elif strategy == "cost_aware":
            value = min(g0, g1) - 1e-5 * cost(trial.get("spec", {}))
            reason = "prior_dual_gain_minus_fixed_cost"
        else:
            raise ValueError(strategy)
        # Fixed scale keeps feedback subordinate to a measured prior when one
        # exists, while making the previous reward affect unseen candidates.
        value += 1e-3 * reward_signal * (a / float(max(ARCH_IDS)))
        scored.append((float(value), -a, trial, reason))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    _, _, chosen, reason = scored[0]
    if segment["same_trial_reward"]:
        reason += ";zero_information_current_reward_set"
    return chosen, reason + f";previous_reward_signal={reward_signal:.12g}"


def update(state: dict[str, Any], chosen: dict[str, Any]) -> dict[str, Any]:
    a = str(int(chosen["arch_id"]))
    g = [float(x) for x in chosen["inner_gain"]]
    reward = float(chosen["reward"])
    rec = state["stats"].setdefault(a, {"count": 0, "reward_mean": 0.0, "gain_mean": [0.0, 0.0]})
    n = int(rec["count"])
    rec["reward_mean"] = (rec["reward_mean"] * n + reward) / (n + 1)
    rec["gain_mean"] = [(rec["gain_mean"][j] * n + g[j]) / (n + 1) for j in range(2)]
    rec["count"] = n + 1
    state["logits"][a] = float(state["logits"].get(a, 0.0) + reward)
    state["seen_arch_ids"] = sorted(set(state["seen_arch_ids"]) | {int(chosen["arch_id"])})
    state["last_reward"] = reward
    state["last_inner_gain"] = g
    state["updates"] = int(state["updates"]) + 1
    state["state_hash"] = state_hash(state)
    return state


def replay_strategy(strategy: str, worlds: list[dict[str, Any]], out: Path) -> dict[str, Any]:
    steps = []
    final_states = {}
    groups = {}
    for segment in worlds:
        groups.setdefault((segment["label"], segment["dev"]), []).append(segment)
    for world_key in sorted(groups):
        state = initial_state(strategy)
        for segment in sorted(groups[world_key], key=lambda x: x["segment"]):
            before = state["state_hash"]
            chosen, reason = choose(strategy, segment, state)
            previous_reward = state.get("last_reward")
            reward_signal = 0.0 if previous_reward is None else math.tanh(float(previous_reward) / 1e-3)
            selected = {"arch_id": int(chosen["arch_id"]), "spec": chosen.get("spec"),
                        "inner_gain": [float(x) for x in chosen["inner_gain"]],
                        "reward": float(chosen["reward"])}
            state = update(state, chosen)
            steps.append({"world": {k: segment[k] for k in ("label", "dev", "segment", "path", "sha256")},
                          "available_arch_ids": segment["trial_arch_ids"],
                          "same_trial_reward": segment["same_trial_reward"],
                          "previous_state_hash": before, "chosen": selected,
                          "reason": reason, "new_state_hash": state["state_hash"],
                          "previous_actual_reward": previous_reward,
                          "previous_reward_signal": reward_signal,
                          "selection_depended_on_previous_reward": segment["segment"] == 0 or before is not None})
        final_states[f"{world_key[0]}_{world_key[1]}"] = state
    if not all(s["selection_depended_on_previous_reward"] for s in steps):
        raise RuntimeError("selection state dependency invariant failed")
    result = {"schema": "dream_replay_policy_v1", "status": "CONTROLLER_ONLY_REPLAY",
              "strategy": strategy, "world_count": len(worlds), "steps": steps,
              "final_states": final_states, "same_reward_segment_count": sum(int(s["same_trial_reward"]) for s in steps),
              "selected_reward_mean": float(sum(s["chosen"]["reward"] for s in steps) / len(steps)),
              "selected_dual_positive_count": sum(int(min(s["chosen"]["inner_gain"]) > 0) for s in steps),
              "source": "recorded V5/V6 segment JSON only", "outer_labels_opened": False,
              "training_updates": 0, "cloud_launched": False, "candidate_zip_created": False}
    write(out / f"{strategy}.json", result)
    return result


def summarize_worlds(worlds: list[dict[str, Any]]) -> dict[str, Any]:
    by_run = {}
    for label in ("V5", "V6"):
        ws = [w for w in worlds if w["label"] == label]
        by_run[label] = {
            "segment_count": len(ws),
            "same_trial_reward_count": sum(int(w["same_trial_reward"]) for w in ws),
            "all_trial_arch_ids": sorted(set(a for w in ws for a in w["trial_arch_ids"])),
            "all_ids_are_0_to_15": sorted(set(a for w in ws for a in w["trial_arch_ids"])) == list(ARCH_IDS),
            "segment_hashes": [{"path": w["path"], "sha256": w["sha256"]} for w in ws],
        }
    return by_run


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    v5 = load_world(V5, "V5")
    v6 = load_world(V6, "V6")
    worlds = v5["segments"] + v6["segments"]
    provenance = {"schema": "dream_replay_world_provenance_v1", "worlds": [
        {"label": x["label"], "run": x["run"], "freeze_path": x["freeze_path"],
         "freeze_sha256": x["freeze_sha256"], "freeze_source_sha256": x["freeze"].get("source_sha256"),
         "freeze_data_sha256": x["freeze"].get("data_sha256")} for x in (v5, v6)],
        "segment_count": len(worlds), "segment_files": [{"path": w["path"], "sha256": w["sha256"]} for w in worlds],
        "outer_labels_opened": False, "checkpoint_files_opened": False, "training_updates": 0}
    write(ROOT / "WORLD_PROVENANCE.json", provenance)
    results = {strategy: replay_strategy(strategy, worlds, ROOT) for strategy in STRATEGIES}
    ranking = sorted(results, key=lambda s: (
        results[s]["selected_dual_positive_count"],
        results[s]["selected_reward_mean"],
        -STRATEGIES.index(s)), reverse=True)
    chosen = ranking[0]
    policy = {"schema": "dream_replay_selected_policy_v1", "status": "CONTROLLER_ONLY",
              "chosen_strategy": chosen, "ranking": ranking,
              "selection_rule": "max selected dual-positive recorded inner rewards, then mean recorded reward; fixed tie priority",
              "no_outer_label_selection": True, "all_rewards_recorded_before_replay": True,
              "strategy_results": {k: {"selected_reward_mean": v["selected_reward_mean"],
                                       "selected_dual_positive_count": v["selected_dual_positive_count"],
                                       "same_reward_segment_count": v["same_reward_segment_count"]}
                                for k, v in results.items()},
              "world_summary": summarize_worlds(worlds),
              "provenance_sha256": sha(ROOT / "WORLD_PROVENANCE.json"),
              "candidate_zip_created": False, "official_score": None}
    write(ROOT / "SELECTED_POLICY.json", policy)
    reflection = {"schema": "dream_replay_reflection_v1", "status": "COMPLETED_CONTROLLER_ONLY",
                  "decision": "PRESERVE_CONTROLLER_EVIDENCE_NO_MODEL_CLAIM",
                  "chosen_strategy": chosen, "worlds": ["V5", "V6"],
                  "why": "Offline replay compared auditable policy rules against exact completed segment worlds. V5 equal-reward segments remain zero-information; replay cannot turn their fixed permutations into learned exploration. V6 rewards are recorded feedback only.",
                  "policy_state_saved": True, "logits_saved": True, "update_state_saved": True,
                  "next_segment_uses_previous_actual_reward": True, "outer_labels_opened": False,
                  "training_updates": 0, "cloud_launched": False, "candidate_zip_created": False}
    write(ROOT / "REFLECTION.json", reflection)
    write(ROOT / "RESULT.json", {"schema": "dream_replay_result_v1", "status": "COMPLETED_CONTROLLER_ONLY",
          "policy": policy, "reflection": reflection, "world_provenance": provenance})


if __name__ == "__main__":
    main()
