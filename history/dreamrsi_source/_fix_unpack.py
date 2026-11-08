from pathlib import Path
p=Path(r"D:\AI+钢铁\决赛\方法框架\dreamrsi\dream.py")
t=p.read_text(encoding="utf-8")
t=t.replace("for grid, branches, depth in worlds:", "for grid, branches in worlds:")
t=t.replace("replay.simulate(p, grid, branches, depth, budget=12, k=3, lam=self.lam)",
            "replay.simulate(p, grid, branches, budget=12, k=3, lam=self.lam)")
p.write_text(t,encoding="utf-8")
import ast; ast.parse(t); print("dream.evaluate 解包已修复")
