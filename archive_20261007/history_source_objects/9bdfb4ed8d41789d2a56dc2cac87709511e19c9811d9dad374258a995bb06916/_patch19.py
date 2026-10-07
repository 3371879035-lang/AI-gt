from pathlib import Path
p=Path(r"Z:\GPU_KIT\dream_nas.py"); t=p.read_text(encoding="utf-8")
t=t.replace('    z=np.load(str(yard)); folds={k:z[k] for k in z.files}',
            '    yard=Path(a.data)/"yardstick.npz"\n    z=np.load(str(yard)); folds={k:z[k] for k in z.files}',1)
p.write_text(t,encoding="utf-8"); import ast; ast.parse(t); print("yard defined inline")