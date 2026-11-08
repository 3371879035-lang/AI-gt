"""DreamRSI 自驱动训练器：一条命令让竞赛模型自己循环「训练→回放→做梦→改进策略→再训练」，最终产出提交文件。

用法：
  python -m dreamrsi.autotrain --data-dir <数据目录> --minutes 30 --out runs/auto_001
  # 断点续跑：加 --resume；限定家族：--families catboost,rff_gp,local_gp
"""
from __future__ import annotations
import argparse, json, random, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import data, features, cv, zoo, guard
from . import space, ledger as ledger_mod, policy, dream, worlds as worlds_mod
from .engine import load_data, model_from_cfg, evaluate, liveness, score_of
from .engine_v2 import _branch_depth, _best_in_family, make_recipe

def _observed(led):
    obs = {}
    for n in led.nodes:
        if n.status == "accepted" and "score" in n.metrics:
            cnt = sum(1 for m in led.nodes if m.cfg["family"] == n.cfg["family"] and m.created <= n.created)
            obs[(n.cfg["family"], cnt - 1)] = n.metrics["score"]
    return obs

def _promote(led, D, groups, seed):
    acc = [n for n in led.nodes if n.status == "accepted" and "score" in n.metrics]
    acc.sort(key=lambda n: -n.metrics["score"])
    if not acc:
        return None, []
    w = worlds_mod.build_worlds(D["Xtr"], D["ytr"], groups=groups, seed=seed)
    checks = []
    for n in acc[:3]:
        r = worlds_mod.eval_worlds(n.cfg, D, w, model_from_cfg)
        checks.append({"node_id": n.node_id, "cfg": n.cfg, "worlds": r})
    checks.sort(key=lambda c: (-c["worlds"]["mean"], -c["worlds"]["worst"]))
    return checks[0], checks

def run(data_dir, out, minutes=30, k=3, m_revisions=24, folds_n=3, seed=891,
        families=None, resume=False, max_evals=200, cv_mode="random"):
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
    state_p = out / "state.json"
    state = json.loads(state_p.read_text(encoding="utf-8")) if (resume and state_p.exists()) else {}
    current = policy.Policy(state.get("template", "portfolio"), state.get("beta", 1.0), seed=seed)
    rnd = state.get("round", 0)
    t0 = time.time(); deadline = t0 + minutes * 60
    dreamer = dream.Dreamer(seed=seed, rounds_total=max(1, int(minutes // 2)), m_revisions=m_revisions)
    accepted = len([n for n in led.nodes if n.status == "accepted"])
    print(json.dumps({"stage": "start", "rows": len(D["Xtr"]), "budget_minutes": minutes,
                      "families": space.SPACE["family"], "policy": [current.template, current.beta]},
                     ensure_ascii=False), flush=True)
    while time.time() < deadline and accepted < max_evals:
        # ① 在线探索：当前策略决定这轮测什么
        branches = sorted({n.cfg["family"] for n in led.nodes if n.status == "accepted"}) or list(space.SPACE["family"])
        for f in space.SPACE["family"]:
            if f not in branches: branches.append(f)
        obs, depth = _observed(led), _branch_depth(led)
        actions = current.select(obs, branches, depth, k)
        # ② 训练/评估这些配方（模型真正的"干活"）
        for action in actions:
            if time.time() >= deadline or accepted >= max_evals: break
            cfg = make_recipe(action, led, random.Random(seed + rnd), space.SPACE["family"])
            if led.is_duplicate(cfg) or not liveness(cfg, D)["ok"]: continue
            try:
                met = evaluate(cfg, D, folds)
            except Exception as e:
                led.add(ledger_mod.Node(node_id=space.key(cfg), cfg=cfg, batch=rnd,
                                        hypothesis=f"{current.template}:{current.beta}:{action}",
                                        status="rejected", reason=f"error:{type(e).__name__}"[:120]))
                continue
            led.add(ledger_mod.Node(node_id=space.key(cfg), cfg=cfg, batch=rnd,
                                    hypothesis=f"{current.template}:{current.beta}:{action}",
                                    status="accepted", metrics=met, wall=met["wall"]))
            accepted += 1
        # ③ 做梦：回放模拟器里评估大量策略变体，选最好的上线
        nodes = [{"family": n.cfg["family"], "vec": space.to_vector(n.cfg),
                  "score": n.metrics["score"], "order": n.created} for n in led.nodes
                 if n.status == "accepted" and "score" in n.metrics]
        stalled = led.stall_count() >= 2
        best_pol, rows = dreamer.evaluate(dreamer.propose(current, rnd, stalled=stalled), nodes, seeds=(0, 1, 2, 3))
        if best_pol is not None: current = best_pol
        rnd += 1
        state_p.write_text(json.dumps({"template": current.template, "beta": current.beta,
                                       "round": rnd, "accepted": accepted,
                                       "best": led.frontier()["score"]}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps({"round": rnd - 1, "accepted": accepted, "best": led.frontier()["score"],
                          "stalled": stalled, "policy": [current.template, round(current.beta, 3)],
                          "left_s": round(deadline - time.time(), 1)}, ensure_ascii=False), flush=True)
    # ④ 晋级 + 产出提交文件
    promotion, checks = _promote(led, D, groups, seed)
    best = promotion or {"cfg": led.frontier()["cfg"], "worlds": led.frontier()["metrics"]}
    m = model_from_cfg(best["cfg"])
    if best["cfg"]["family"].startswith("learners"): m.feature_names = D["names"]
    m.fit(D["Xtr"], D["ytr"]); pred = m.predict(D["Xte"])
    chk = guard.validate_submission(D["ids_te"], pred, expected_rows=len(D["ids_te"]))
    import csv
    with (out / "result.csv").open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f); wr.writerow(["sample_id", "pred_tap_iron", "pred_tap_time_len"])
        for sid, (ir, tv) in zip(D["ids_te"], pred):
            wr.writerow([sid, f"{ir:.10f}", f"{tv:.10f}"])
    report = {"data_dir": str(data_dir), "minutes": minutes, "rounds": rnd, "evaluated": accepted,
              "policy_final": [current.template, current.beta], "frontier": led.frontier(),
              "promoted": promotion, "checks": checks, "candidate_check": chk,
              "family_stats": led.family_stats(), "input_manifest": data.input_manifest(data_dir)}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"stage": "done", "result": str(out / "result.csv"),
                      "evaluated": accepted, "best": led.frontier()["score"],
                      "promoted_world_mean": (promotion or {}).get("worlds", {}).get("mean"),
                      "check": chk}, ensure_ascii=False), flush=True)
    return report

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--m-revisions", type=int, default=24)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--cv", default="random", choices=["random", "group", "time"])
    ap.add_argument("--families", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-evals", type=int, default=200)
    ap.add_argument("--seed", type=int, default=891)
    a = ap.parse_args()
    fams = [f.strip() for f in a.families.split(",")] if a.families else None
    run(a.data_dir, a.out, a.minutes, a.k, a.m_revisions, a.folds, a.seed, fams, a.resume, a.max_evals, a.cv)

if __name__ == "__main__":
    main()