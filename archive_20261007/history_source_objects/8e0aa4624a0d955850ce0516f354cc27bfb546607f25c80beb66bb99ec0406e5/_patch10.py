from pathlib import Path
p=Path(r"Z:\GPU_KIT\dream_nas.py"); t=p.read_text(encoding="utf-8")
old='''                va=folds["%s_idx"%("dev%d"%fi)]; yv=folds["%s_y"%("dev%d"%fi)]
                m=np.ones(len(X),bool); m[va]=False'''
new='''                va=folds["%s_idx"%("dev%d"%fi)]; yv=folds["%s_y"%("dev%d"%fi)]
                col=1 if a.scope=="time" else 0
                m=np.ones(len(X),bool); m[va]=False'''
assert old in t; t=t.replace(old,new,1)
p.write_text(t,encoding="utf-8")
import ast; ast.parse(t); print("col hoisted, syntax OK")