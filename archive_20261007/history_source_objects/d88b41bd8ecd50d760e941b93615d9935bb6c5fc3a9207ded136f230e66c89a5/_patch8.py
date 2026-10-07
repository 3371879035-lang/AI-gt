from pathlib import Path
p=Path(r"Z:\GPU_KIT\dream_nas.py"); t=p.read_text(encoding="utf-8")
old='    z=np.load(str(yard)); folds={k:z[k] for k in z.files}'
new='''    z=np.load(str(yard)); folds={k:z[k] for k in z.files}
    _B=np.load(str(Path(a.data)/"base.npz"))
    BASE={"iron":(_B["iron_train"],_B["iron_test"]),"time":(_B["time_train"],_B["time_test"])}'''
assert old in t and 'BASE={"iron"' not in t.split("def main")[1][:800]
t=t.replace(old,new,1)
p.write_text(t,encoding="utf-8")
import ast; ast.parse(t); print("BASE defined in main, syntax OK")