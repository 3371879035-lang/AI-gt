from pathlib import Path
p=Path(r"D:\AI+钢铁\决赛\方法框架\dreamrsi\engine.py")
t=p.read_text(encoding="utf-8")
t=t.replace('    ap.add_argument("--seed", type=int, default=891)',
            '    ap.add_argument("--seed", type=int, default=891)\n    ap.add_argument("--families", default=None, help="逗号分隔，限制搜索家族（演示用）")')
t=t.replace('    a = ap.parse_args()\n    run(a.data_dir, a.budget, a.batch, a.folds, a.cv, a.out, a.seed)',
            '    a = ap.parse_args()\n    if a.families:\n        allowed = [f.strip() for f in a.families.split(",") if f.strip()]\n        space.SPACE["family"] = [f for f in space.SPACE["family"] if f in allowed]\n        if not space.SPACE["family"]: raise SystemExit("no valid family in --families")\n    run(a.data_dir, a.budget, a.batch, a.folds, a.cv, a.out, a.seed)')
p.write_text(t,encoding="utf-8"); print("engine 已加 --families")
