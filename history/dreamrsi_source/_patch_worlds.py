from pathlib import Path
p=Path(r"D:\AI+钢铁\决赛\方法框架\dreamrsi\engine.py")
t=p.read_text(encoding="utf-8")
# 引入 worlds 并进行跨世界一致性晋级
t=t.replace("import data, features, cv, zoo, guard                     # noqa: E402",
            "import data, features, cv, zoo, guard                     # noqa: E402\nfrom . import worlds as worlds_mod                       # noqa: E402")
old='''    best = led.frontier()
    # 用最优配方全量拟合 + 测试集候选
    if best.get("cfg"):'''
new='''    # ---- 跨世界一致性晋级（DreamRSI 的 worlds 机制）----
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
    if best.get("cfg"):'''
assert old in t
t=t.replace(old,new)
t=t.replace('''              "nodes": len(led.nodes), "accepted": len([n for n in led.nodes if n.status == "accepted"]),''',
'''              "nodes": len(led.nodes), "accepted": len([n for n in led.nodes if n.status == "accepted"]),
              "promotion": promotion,''')
p.write_text(t,encoding="utf-8")
import ast; ast.parse(t); print("engine 已接入 worlds 跨世界晋级")
