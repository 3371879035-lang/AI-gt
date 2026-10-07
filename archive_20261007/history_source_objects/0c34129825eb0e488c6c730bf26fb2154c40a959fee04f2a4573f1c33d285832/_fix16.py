from pathlib import Path
p=Path(r"Z:\GPU_KIT\integrated.py"); t=p.read_text(encoding="utf-8")
t=t.replace("s.tr=nn.TransformerEncoder(enc,layers); s.h=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,2))",
            "s.tr=nn.TransformerEncoder(enc,layers); s.h=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,1))")
t=t.replace("        return s.h(s.tr(h)[:,0])","        return s.h(s.tr(h)[:,0]).squeeze(-1)")
t=t.replace("        return (o*sd+mu).cpu().numpy()","        return (o*sd+mu).squeeze(-1).cpu().numpy()")
p.write_text(t,encoding="utf-8"); import ast; ast.parse(t); print("FT head -> scalar per target (shape fixed)")