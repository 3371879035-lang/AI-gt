"""Dream-RSI v2 引擎：论文三段循环的工程实现（在线探索 -> 回放模拟器 -> 做梦改进策略）。"""
from __future__ import annotations
import argparse, json, random, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import data, features, cv, zoo, guard
from . import space, ledger as ledger_mod, policy, replay, dream, worlds as worlds_mod
from .engine import load_data, model_from_cfg, evaluate, liveness, score_of

def _branch_depth(led):
    depth = {}
    for n in led.nodes:
        if n.status != "accepted": continue
        f = n.cfg["family"]; depth[f] = depth.get(f, 0) + 1
    return depth

def _best_in_family(led, fam):
    best = None
    for n in led.nodes:
        if n.status == "accepted" and n.cfg["family"] == fam and "score" in n.metrics:
            if best is None or n.metrics["score"] > best.metrics["score"]:
                best = n
    return best

def make_recipe(action, led, rng, allowed):
    kind, fam = action
    if fam not in allowed:
        fam = rng.choice(allowed)
    if kind == "refine":
        parent = _best_in_family(led, fam)
        if parent:
            cfg = space.neighbors(parent.cfg, rng, n=1)[0]
            cfg["family"] = fam
            return cfg
    return {**space.sample(rng), "family": fam}

def run(data_dir, budget=9, k=3, rounds=3, m_revisions=16, cv_mode="random", folds_n=3,
        seed=891, out="runs/dream_v2", families=None):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    if families:
        space.SPACE["family"] = [f for f in space.SPACE["family"] if f in families]
    D = load_data(data_dir)
    groups = None
    try:
        import pandas as pd
        groups = pd.read_csv(Path(data_dir) / "train_samples.csv")["spout_no"].to_numpy()
    except Exception:
        pass
    folds = cv.make_folds(len(D["Xtr"]), mode=cv_mode, n_splits=folds_n, seed=seed + 7)
    led = ledger_mod.Ledger(out / "ledger.jsonl")
    rng = random.Random(seed)
    current = policy.Policy("portfolio", 1.0, seed=seed)
    dreamer = dream.Dreamer(seed=seed, rounds_total=rounds, m_revisions=m_revisions)
    accepted, rnd = 0, 0
    while accepted < budget:
        # ---------- ① Online explore ----------
        branches = sorted({n.cfg["family"] for n in led.nodes if n.status == "accepted"})
        for fam in space.SPACE["family"]:
            if fam not in branches: branches.append(fam)
        observed = {}
        for n in led.nodes:
            if n.status == "accepted" and "score" in n.metrics:
                observed[(n.cfg["family"], sum(1 for m in led.nodes if m.cfg["family"] == n.cfg["family"] and m.created <= n.created) - 1)] = n.metrics["score"]
        depth = _branch_depth(led)
        actions = current.select(observed, branches, depth, k)
        t0 = time.time()
        for action in actions:
            if accepted >= budget: break
            cfg = make_recipe(action, led, rng, space.SPACE["family"])
            if led.is_duplicate(cfg): continue
            if not liveness(cfg, D)["ok"]: continue
            try:
                met = evaluate(cfg, D, folds)
            except Exception as e:
                led.add(ledger_mod.Node(node_id=space.key(cfg), cfg=cfg, batch=rnd,
                                        hypothesis=f"{current.template} beta={current.beta} {action}",
                                        status="rejected", reason=f"error:{type(e).__name__}:{e}"[:160]))
                continue
            led.add(ledger_mod.Node(node_id=space.key(cfg), cfg=cfg, batch=rnd,
                                    hypothesis=f"{current.template} beta={current.beta} {action}",
                                    status="accepted", metrics=met, wall=met["wall"]))
            accepted += 1
        # ---------- ② 回放模拟器 + ③ 做梦改进策略 ----------
        nodes = [{"family": n.cfg["family"], "vec": space.to_vector(n.cfg),
                  "score": n.metrics["score"], "order": n.created} for n in led.nodes
                 if n.status == "accepted" and "score" in n.metrics]
        stalled = led.stall_count() >= 2
        cands = dreamer.propose(current, rnd, stalled=stalled)
        best_pol, rows = dreamer.evaluate(cands, nodes, seeds=(0, 1, 2, 3))
        if best_pol is not None:
            current = best_pol
        top = rows[:3]
        print(json.dumps({"round": rnd, "accepted": accepted, "best_score": led.frontier()["score"],
                          "stalled": stalled, "next_policy": [current.template, round(current.beta, 3)],
                          "dream_top": [[round(v, 4), p.template, round(p.beta, 3)] for v, p in top],
                          "seconds": round(time.time() - t0, 1)}, ensure_ascii=False), flush=True)
        rnd += 1
    # ---------- 跨世界一致性晋级 ----------
    acc = [n for n in led.nodes if n.status == "accepted" and "score" in n.metrics]
    acc.sort(key=lambda n: -n.metrics["score"])
    promotion = None
    if acc:
        w = worlds_mod.build_worlds(D["Xtr"], D["ytr"], groups=groups, seed=seed)
        checks = []
        for n in acc[:2]:
            r = worlds_mod.eval_worlds(n.cfg, D, w, model_from_cfg)
            checks.append({"node_id": n.node_id, "cfg": n.cfg, "worlds": r})
        checks.sort(key=lambda c: (-c["worlds"]["mean"], -c["worlds"]["worst"]))
        promotion = checks[0]
    best = promotion or {"cfg": led.frontier()["cfg"], "worlds": led.frontier()["metrics"]}
    # 候选输出
    m = model_from_cfg(best["cfg"])
    if best["cfg"]["family"].startswith("learners"): m.feature_names = D["names"]
    m.fit(D["Xtr"], D["ytr"]); pred = m.predict(D["Xte"])
    chk = guard.validate_submission(D["ids_te"], pred, expected_rows=len(D["ids_te"]))
    import csv
    with (out / "candidate.csv").open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f); wr.writerow(["sample_id", "pred_tap_iron", "pred_tap_time_len"])
        for sid, (ir, tv) in zip(D["ids_te"], pred):
            wr.writerow([sid, f"{ir:.10f}", f"{tv:.10f}"])
    report = {"data_dir": str(data_dir), "budget": budget, "rounds": rnd,
              "policy_final": [current.template, current.beta],
              "frontier": led.frontier(), "promotion": promotion,
              "family_stats": led.family_stats(), "candidate_check": chk,
              "dream_history": dreamer.history,
              "input_manifest": data.input_manifest(data_dir)}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1)[:2500], flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--budget", type=int, default=9)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--m-revisions", type=int, default=16)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--cv", default="random", choices=["random", "group", "time"])
    ap.add_argument("--families", default=None)
    ap.add_argument("--out", default="runs/dream_v2")
    ap.add_argument("--seed", type=int, default=891)
    a = ap.parse_args()
    fams = [f.strip() for f in a.families.split(",")] if a.families else None
    run(a.data_dir, a.budget, a.k, a.rounds, a.m_revisions, a.cv, a.folds, a.seed, a.out, fams)

if __name__ == "__main__":
    main()