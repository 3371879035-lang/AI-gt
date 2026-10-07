from pathlib import Path
p=Path(r"Z:\GPU_KIT\cat_iron.py"); t=p.read_text(encoding="utf-8")
t=t.replace('np.savez_compressed(str(OUT/"fold%d_seeds.npz"%fi),preds=P,base=base,y=yv)','np.savez_compressed(str(OUT/("fold%d_seeds.npz"%fi)),preds=P,base=base,y=yv)')
t=t.replace('np.savez_compressed(str(OUT/"test_shard%d.npz"%shard),preds=np.stack(full))','np.savez_compressed(str(OUT/("test_shard%d.npz"%shard)),preds=np.stack(full))')
p.write_text(t,encoding="utf-8")
import ast; ast.parse(t); print("cat_iron path fix OK")