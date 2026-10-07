from pathlib import Path
p=Path(r"D:\AI+钢铁5\复赛提交文档\01_算法代码\time_pipeline\重训专家\train_time_expert.py")
t=p.read_text(encoding="utf-8")
old='''    if a.family == "poolT":
        D = load("dist", HERE / "distribution.py")
    else:
        D = load("distx", HERE / "distribution_x.py")
        table = CFGPOOL if a.family == "cfgpool" else XPOOL
        if a.family == "xpool":
            cfg["inner_fraction"] = 0.3
        if not a.variant or a.variant not in table:'''
new='''    # 三个家族共用分布神经模型 distribution_x.py（poolT 亦如此，见历史脚本 repro_fresh_40.py）
    D = load("distx", HERE / "distribution_x.py")
    if a.family == "poolT":
        cfg["inner_fraction"] = 0.3          # poolT 的历史配置：recipe + inner_fraction=0.3
    else:
        table = CFGPOOL if a.family == "cfgpool" else XPOOL
        if a.family == "xpool":
            cfg["inner_fraction"] = 0.3      # xpool 的历史配置：BASE + inner_fraction=0.3
        if not a.variant or a.variant not in table:'''
assert old in t
t=t.replace(old,new)
p.write_text(t,encoding="utf-8")
print("已修正 poolT 模型与配置")
