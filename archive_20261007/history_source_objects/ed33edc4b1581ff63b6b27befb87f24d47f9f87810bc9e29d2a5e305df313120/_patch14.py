from pathlib import Path
p=Path(r"Z:\GPU_KIT\dream_nas.py"); t=p.read_text(encoding="utf-8")
t=t.replace('            self.acts=[acts[self.act_name]() for _ in range(cfg["depth"])]',
            '            self.acts=nn.ModuleList([acts[self.act_name]() for _ in range(cfg["depth"])])')
t=t.replace('            self.lns=[nn.LayerNorm(cfg["width"]) if "ln" in self.arch else nn.Identity() for _ in range(cfg["depth"])]',
            '            self.lns=nn.ModuleList([nn.LayerNorm(cfg["width"]) if "ln" in self.arch else nn.Identity() for _ in range(cfg["depth"])])')
p.write_text(t,encoding="utf-8")
import ast; ast.parse(t)
assert "nn.ModuleList([acts[" in t and "self.lns=nn.ModuleList(" in t
print("ModuleList fix OK")