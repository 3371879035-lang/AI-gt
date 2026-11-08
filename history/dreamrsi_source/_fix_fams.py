from pathlib import Path
p=Path(r"D:\AI+钢铁\决赛\方法框架\dreamrsi\evolve.py")
t=p.read_text(encoding="utf-8")
t=t.replace('FAMS = ["catboost", "rff_gp", "local_gp", "learners:feature_attention", "learners:resmlp"]',
            'FAMS = ["catboost", "rff_gp", "local_gp"]  # 演示用快速家族；learners 家族可在预算充足时加入')
p.write_text(t,encoding="utf-8"); print("FAMS 已限制为快速家族")
