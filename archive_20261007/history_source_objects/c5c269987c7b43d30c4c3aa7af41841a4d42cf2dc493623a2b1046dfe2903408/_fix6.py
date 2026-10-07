from pathlib import Path
p=Path(r"Z:\GPU_KIT\rsi_loop.py"); t=p.read_text(encoding="utf-8")
old="Btr=np.vstack([folds['dev%d_base'%g][:,ti] for g in range(3) if g!=f])"
new="Btr=np.concatenate([folds['dev%d_base'%g][:,ti] for g in range(3) if g!=f])"
assert old in t; t=t.replace(old,new,1)
p.write_text(t,encoding="utf-8"); print("concatenate fix OK")