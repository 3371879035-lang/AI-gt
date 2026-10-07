from pathlib import Path
p=Path(r"Z:\GPU_KIT\minipfn.py"); t=p.read_text(encoding="utf-8")
t=t.replace("c=s.xe(ctx_x)+s.ye(ctx_y); q=s.xe(q_x).unsqueeze(1)","c=s.xe(ctx_x)+s.ye(ctx_y); q=s.xe(q_x).unsqueeze(0)")
p.write_text(t,encoding="utf-8"); assert "unsqueeze(0)" in t; print("shape fix OK")