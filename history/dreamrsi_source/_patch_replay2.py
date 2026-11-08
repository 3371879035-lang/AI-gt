from pathlib import Path
p=Path(r"D:\AI+钢铁\决赛\方法框架\dreamrsi\dream.py")
t=p.read_text(encoding="utf-8")
t=t.replace("from . import policy, replay", "from . import policy, replay2 as replay")
old='''        worlds = replay.replay_worlds(ledger_nodes, seeds=seeds)'''
new='''        worlds = replay.replay_worlds(ledger_nodes, seeds=seeds)  # 代理增强回放'''
assert old in t
t=t.replace(old,new)
old2='''        rows.sort(key=lambda t: -t[0])
        best_v = rows[0][0] if rows else 0.0'''
new2='''        rows.sort(key=lambda t: -t[0])
        best_v = rows[0][0] if rows else 0.0
        self.last_spread = float(np.std([v for v, _ in rows])) if rows else 0.0'''
assert old2 in t
t=t.replace(old2,new2)
t=t.replace("import hashlib, json, random", "import hashlib, json, random\nimport numpy as np")
p.write_text(t,encoding="utf-8")
import ast; ast.parse(t); print("dream.py 已切换到代理回放，并记录奖励离散度")
