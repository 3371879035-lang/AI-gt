import json, re
from pathlib import Path
q = Path(r"D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-张一涵\AIC-2026-53177580-代码工程\e235_warm_expert\DEPLOYMENT_FREEZE.json")
t = q.read_text(encoding="utf-8")
d = json.loads(t)
n = 0
def fix(o):
    global n
    if isinstance(o, dict): return {k: fix(v) for k, v in o.items()}
    if isinstance(o, list): return [fix(v) for v in o]
    if isinstance(o, str) and "AI+钢铁2" in o:
        n += 1
        i = o.find("20261002_until22")
        return o[i + len("20261002_until22") + 1:] if i >= 0 else o
    return o
d2 = fix(d)
q.write_text(json.dumps(d2, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("清理处数:", n)
print("剩余含旧盘字样:", "AI+钢铁2" in q.read_text(encoding="utf-8"))