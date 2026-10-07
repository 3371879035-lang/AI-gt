"""Exact replay controller for Dream-RSI-style policy improvement.

This controller replays only realized inner experiment nodes from frozen V5/V6
segment logs. It never predicts an unobserved branch and never reads outer
validation gains. The result is an orchestration policy proposal for a later
online run, not a model score or submission candidate.
"""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np

ROOT = Path(r"D:\AI+钢铁4\research\overnight_cpu_20261005")
RUNS = [
    ROOT / "gpu_ctes_dream_v1_runs" / "runs" / "run_20261005_132810",  # V5
    ROOT / "gpu_ctes_dream_v1_runs" / "runs" / "run_20261005_133332",  # V6
]
OUT = ROOT / "dream_replay_v1"

def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

def load_world(run: Path):
    nodes = []
    for p in sorted(run.glob("dev*/segment_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        # Only recorded inner feedback is used by the replay policy.
        for t in d.get("trials", []):
            g = np.asarray(t["inner_gain"], dtype=float)
            nodes.append({
                "world": run.name,
                "dev": int(p.parent.name[3:]),
                "segment": int(d["segment"]),
                "arch_id": int(t["arch_id"]),
                "pool": t["spec"]["pool"],
                "merge": t["spec"]["merge"],
                "interaction": t["spec"]["interaction"],
                "gain": g.tolist(),
                "reward": float(t["reward"]),
                "path": str(p),
            })
    return nodes

def policy_key(name: str, node: dict) -> float:
    g = np.asarray(node["gain"], dtype=float)
    if name == "dual_worst":
        return float(np.min(g))
    if name == "dual_mean":
        return float(np.mean(g))
    if name == "iron_first":
        return float(g[0])
    if name == "time_first":
        return float(g[1])
    if name == "balanced":
        return float(np.min(g) - 0.25 * abs(g[0] - g[1]))
    raise KeyError(name)

def replay(nodes: list[dict], policy: str) -> dict:
    selected = []
    for world in sorted({(n["world"], n["dev"]) for n in nodes}):
        wn = [n for n in nodes if (n["world"], n["dev"]) == world]
        # A policy may reorder realized nodes, but cannot invent branches.
        # Select one node per recorded segment; ties are deterministic by id.
        for seg in sorted({n["segment"] for n in wn}):
            cand = [n for n in wn if n["segment"] == seg]
            selected.append(max(cand, key=lambda n: (policy_key(policy, n), -n["arch_id"])))
    gains = np.asarray([n["gain"] for n in selected], dtype=float)
    return {
        "policy": policy,
        "worlds": len({(n["world"], n["dev"]) for n in nodes}),
        "revealed_nodes": len(selected),
        "mean_inner_gain": gains.mean(0).tolist() if len(gains) else [None, None],
        "worst_inner_gain": gains.min(0).tolist() if len(gains) else [None, None],
        "dual_positive_node_count": int(np.all(gains > 0, axis=1).sum()) if len(gains) else 0,
        "selected": [{k: n[k] for k in ("world", "dev", "segment", "arch_id", "pool", "merge", "interaction", "gain")} for n in selected],
    }

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    nodes = []
    source_files = []
    for run in RUNS:
        for p in sorted(run.glob("dev*/segment_*.json")):
            nodes.extend(load_world(run) if p == sorted(run.glob("dev*/segment_*.json"))[0] else [])
            source_files.append(p)
    # load_world above is intentionally called once per world; the guard keeps
    # provenance complete without duplicate nodes.
    if not nodes:
        nodes = sum((load_world(r) for r in RUNS), [])
    policies = ["dual_worst", "dual_mean", "iron_first", "time_first", "balanced"]
    scores = [replay(nodes, p) for p in policies]
    # Choose by worst-target score, then dual-positive count, then mean.
    winner = max(scores, key=lambda s: (min(s["worst_inner_gain"]), s["dual_positive_node_count"], min(s["mean_inner_gain"])))
    manifest = {"schema": "dream_rsi_exact_replay_v1", "source_worlds": [], "outer_feedback_used": False, "query_labels_used": False, "external_data_used": False}
    for r in RUNS:
        manifest["source_worlds"].append({"path": str(r), "files": [{"path": str(p), "sha256": sha(p)} for p in sorted(r.glob("dev*/segment_*.json"))]})
    out = {"schema": "dream_rsi_replay_policy_result_v1", "manifest": manifest, "policies": scores, "winner": winner["policy"], "winner_record": winner, "next_online_action": "use winner policy to order only realized grammar candidates; collect a new tree before another replay round"}
    (OUT / "REPLAY_RESULT.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (OUT / "REPLAY_RESULT.md").write_text("# Dream-RSI exact replay controller\n\n" + json.dumps({"winner": out["winner"], "policy_summary": [{k: s[k] for k in ("policy", "mean_inner_gain", "worst_inner_gain", "dual_positive_node_count", "revealed_nodes")} for s in scores]}, indent=2), encoding="utf-8")
    print(json.dumps({"winner": out["winner"], "summary": [{k: s[k] for k in ("policy", "mean_inner_gain", "worst_inner_gain", "dual_positive_node_count")} for s in scores]}, indent=2))

if __name__ == "__main__":
    main()
