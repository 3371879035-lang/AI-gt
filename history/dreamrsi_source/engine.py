"""DreamRSI 引擎：Dream 采样 + RRSI 正则 + 分级门控，自动跑实验账本。"""
from __future__ import annotations
import argparse, json, random, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import data, features, cv, zoo, guard                     # noqa: E402
from . import worlds as worlds_mod                       # noqa: E402
from . import space, ledger as ledger_mod, surrogate      # noqa: E402

def wmape(y, p): return float(np.abs(y - p).sum() / y.sum())

def score_of(iron, tm): return float(100 * (1 - 0.5 * iron - 0.5 * tm))

def load_data(data_dir, ratios=1):
    d = data.load_all(data_dir)
    Xtr, names, _ = features.build_features(d["Xtr"], d["feature_names"], use_ratios=bool(ratios))
    Xte, _, _ = features.build_features(d["Xte"], d["feature_names"], use_ratios=bool(ratios))
    return dict(ids_tr=d["ids_tr"], Xtr=Xtr, ytr=d["ytr"], ids_te=d["ids_te"], Xte=Xte, names=names)

def model_from_cfg(cfg):
    fam = cfg["family"]
    if fam == "catboost":
        return zoo.make_model({"name": "catboost", "loss": cfg["loss"], "depth": cfg["depth"],
                               "iterations": cfg["iterations"], "lr": cfg["lr"], "l2": cfg["l2"],
                               "bags": cfg["bags"]})
    if fam.startswith("learners:"):
        return zoo.make_model({"name": "learners", "family": fam.split(":", 1)[1],
                               "target": "log" if cfg["target_transform"] == "log" else "latent",
                               "representation": "standard"})
    return zoo.make_model({"name": fam})

def evaluate(cfg, D, folds, seed=891):
    t0 = time.time()
    y = D["ytr"]; P = np.zeros_like(y)
    for tr, va in folds:
        m = model_from_cfg(cfg)
        if cfg["family"].startswith("learners"): m.feature_names = D["names"]
        m.fit(D["Xtr"][tr], y[tr]); P[va] = m.predict(D["Xtr"][va])
    iron, tm = wmape(y[:, 0], P[:, 0]), wmape(y[:, 1], P[:, 1])
    return {"iron": round(iron, 6), "time": round(tm, 6), "score": round(score_of(iron, tm), 4),
            "wall": round(time.time() - t0, 1)}

def liveness(cfg, D):
    issues = []
    if cfg["family"] == "catboost" and cfg["bags"] < 1: issues.append("bags<1")
    if cfg["family"].startswith("learners") and len(D["Xtr"]) < 50: issues.append("too few rows")
    return {"ok": not issues, "issues": issues}

def run(data_dir, budget=8, batch=4, folds_n=3, cv_mode="random", out="runs/dream", seed=891):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    D = load_data(data_dir)
    folds = cv.make_folds(len(D["Xtr"]), mode=cv_mode, n_splits=folds_n, seed=seed + 7)
    led = ledger_mod.Ledger(out / "ledger.jsonl")
    rng = random.Random(seed)
    dream = surrogate.DreamSurrogate(seed=seed)
    done = len(led.nodes)
    b = max([n.batch for n in led.nodes], default=-1) + 1
    frontier_before = led.frontier()["score"]
    while done < budget:
        n_now = min(batch, budget - done)
        if done == 0:
            cands = [space.sample(rng) for _ in range(n_now)]
            hypothesis = "cold-start random batch"
        else:
            dream.fit(led)
            cands = dream.propose(led, n=n_now, rng=rng)
            hypothesis = "surrogate UCB proposal"
        # RRSI 停滞处理：连续 >=2 个 batch 无前沿提升 -> 强制探索未覆盖家族
        if led.stall_count() >= 2:
            stats = led.family_stats()
            unseen = [f for f in space.SPACE["family"] if f not in stats]
            if unseen:
                f = rng.choice(unseen)
                cands[0] = {**space.sample(rng), "family": f}
                hypothesis += " + stall redirect to unseen family " + f
        for cfg in cands:
            if led.is_duplicate(cfg):
                continue
            lv0 = liveness(cfg, D)
            if not lv0["ok"]:
                led.add(ledger_mod.Node(node_id=space.key(cfg), cfg=cfg, batch=b, hypothesis=hypothesis,
                                        status="rejected", reason="liveness:" + ",".join(lv0["issues"])))
                continue
            try:
                met = evaluate(cfg, D, folds)
                led.add(ledger_mod.Node(node_id=space.key(cfg), cfg=cfg, batch=b, hypothesis=hypothesis,
                                        status="accepted", metrics=met, wall=met["wall"]))
            except Exception as e:
                led.add(ledger_mod.Node(node_id=space.key(cfg), cfg=cfg, batch=b, hypothesis=hypothesis,
                                        status="rejected", reason=f"error:{type(e).__name__}:{e}"[:200]))
        b += 1
        done = len([n for n in led.nodes if n.status == "accepted"])
        print(f"[batch {b-1}] accepted={done} frontier={led.frontier()['score']} stall={led.stall_count()}", flush=True)
    # ---- 跨世界一致性晋级（DreamRSI 的 worlds 机制）----
    accepted = [n for n in led.nodes if n.status == "accepted" and "score" in n.metrics]
    accepted.sort(key=lambda n: -n.metrics["score"])
    promotion = None
    if accepted:
        import pandas as pd
        groups = None
        try:
            groups = pd.read_csv(Path(data_dir) / "train_samples.csv")["spout_no"].to_numpy()
        except Exception:
            pass
        worlds = worlds_mod.build_worlds(D["Xtr"], D["ytr"], groups=groups, seed=seed)
        checks = []
        for n in accepted[:2]:
            r = worlds_mod.eval_worlds(n.cfg, D, worlds, model_from_cfg)
            checks.append({"node_id": n.node_id, "cfg": n.cfg, "worlds": r})
            n.metrics["world_mean"] = r["mean"]; n.metrics["world_worst"] = r["worst"]
            n.metrics["world_consistency"] = r["consistency"]
        checks.sort(key=lambda c: (-c["worlds"]["mean"], -c["worlds"]["worst"]))
        promotion = checks[0]
    best = led.frontier()
    if promotion:
        best = {"score": promotion["worlds"]["mean"], "node_id": promotion["node_id"],
                "cfg": promotion["cfg"], "metrics": promotion["worlds"], "promoted_by": "worlds"}
    # 用最优配方全量拟合 + 测试集候选
    if best.get("cfg"):
        Dfull = load_data(data_dir)
        m = model_from_cfg(best["cfg"])
        if best["cfg"]["family"].startswith("learners"): m.feature_names = Dfull["names"]
        m.fit(Dfull["Xtr"], Dfull["ytr"])
        pred = m.predict(Dfull["Xte"])
        chk = guard.validate_submission(Dfull["ids_te"], pred, expected_rows=len(Dfull["ids_te"]))
        import csv
        with (out / "candidate.csv").open("w", encoding="utf-8", newline="") as f:
            wr = csv.writer(f); wr.writerow(["sample_id", "pred_tap_iron", "pred_tap_time_len"])
            for sid, (ir, tv) in zip(Dfull["ids_te"], pred):
                wr.writerow([sid, f"{ir:.10f}", f"{tv:.10f}"])
    else:
        chk = {"ok": False, "issues": ["no accepted node"]}
    report = {"data_dir": str(data_dir), "budget": budget, "batch": batch, "folds": folds_n,
              "frontier_before": frontier_before, "frontier_after": led.frontier(),
              "stall": led.stall_count(), "family_stats": led.family_stats(),
              "nodes": len(led.nodes), "accepted": len([n for n in led.nodes if n.status == "accepted"]),
              "promotion": promotion,
              "candidate_check": chk,
              "input_manifest": data.input_manifest(data_dir)}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1)[:3000], flush=True)
    return report

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--budget", type=int, default=8)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--cv", default="random", choices=["random", "group", "time"])
    ap.add_argument("--out", default="runs/dream")
    ap.add_argument("--seed", type=int, default=891)
    ap.add_argument("--families", default=None, help="逗号分隔，限制搜索家族（演示用）")
    a = ap.parse_args()
    if a.families:
        allowed = [f.strip() for f in a.families.split(",") if f.strip()]
        space.SPACE["family"] = [f for f in space.SPACE["family"] if f in allowed]
        if not space.SPACE["family"]: raise SystemExit("no valid family in --families")
    run(a.data_dir, a.budget, a.batch, a.folds, a.cv, a.out, a.seed)

if __name__ == "__main__":
    main()