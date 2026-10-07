from pathlib import Path
p=Path(r"Z:\GPU_KIT\domainshift.py"); t=p.read_text(encoding="utf-8")
t=t.replace("z=np.load(D+'/yardstick.npz')","z=np.load(str(D/'yardstick.npz'))")
p.write_text(t,encoding="utf-8"); assert "np.load(str(D/'yardstick.npz'))" in t; print("path fix OK")