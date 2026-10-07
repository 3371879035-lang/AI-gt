from pathlib import Path
p=Path(r"Z:\GPU_KIT\newfuncs.py"); t=p.read_text(encoding="utf-8")
t=t.replace("for sd in (11,)","for sd in (11,22)").replace("epochs=150","epochs=300")
p.write_text(t,encoding="utf-8")
print("restored full budget:", "epochs=300" in t, "| seeds back:", "for sd in (11,22)" in t)