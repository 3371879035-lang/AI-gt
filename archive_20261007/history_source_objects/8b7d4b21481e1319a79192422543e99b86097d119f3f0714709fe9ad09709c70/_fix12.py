from pathlib import Path
p=Path(r"Z:\GPU_KIT\newfuncs.py"); t=p.read_text(encoding="utf-8")
for a,b in [("D+'/train_features.csv'","D/'train_features.csv'"),("D+'/train_samples.csv'","D/'train_samples.csv'"),
            ("D+'/yardstick.npz'","D/'yardstick.npz'")]:
    t=t.replace(a,b)
p.write_text(t,encoding="utf-8"); import ast; ast.parse(t); print("concat fix OK")