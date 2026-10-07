from pathlib import Path
p=Path(r"Z:\GPU_KIT\dreamed_structs.py"); t=p.read_text(encoding="utf-8")
t=t.replace("def __init__(s,ng=4,h=64,out=2):\n        super().__init__()","def __init__(s,ng=None,h=64,out=2):\n        super().__init__(); ng=ng or len(GROUPS)")
p.write_text(t,encoding="utf-8"); assert "ng=ng or len(GROUPS)" in t; print("MoE router fixed")