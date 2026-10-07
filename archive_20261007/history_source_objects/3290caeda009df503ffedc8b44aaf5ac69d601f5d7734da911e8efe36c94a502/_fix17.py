from pathlib import Path
p=Path(r"Z:\GPU_KIT\newfuncs.py"); t=p.read_text(encoding="utf-8")
old="""        if WHICH=='ftt':
            outs=[pred_ftt(*fit_ftt(X[tr],Y[tr],seed=sd),X[va]) for sd in (11,22)][0:1]
            P=np.mean([pred_ftt(*fit_ftt(X[tr],Y[tr],seed=sd,epochs=300),X[va]) for sd in (11,22)],0)"""
new="""        if WHICH=='ftt':
            P=np.mean([pred_ftt(*fit_ftt(X[tr],Y[tr],seed=sd,epochs=300),X[va]) for sd in (11,22)],0)"""
assert old in t; t=t.replace(old,new,1)
p.write_text(t,encoding="utf-8"); import ast; ast.parse(t); print("FT-Transformer 4x redundancy removed (2 trainings per fold-target)")