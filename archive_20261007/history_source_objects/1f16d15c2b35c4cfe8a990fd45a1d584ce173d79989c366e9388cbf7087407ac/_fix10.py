from pathlib import Path
p=Path(r"Z:\GPU_KIT\dream_nas.py"); t=p.read_text(encoding="utf-8")
t=t.replace('json.dump({"space":SPACE,"log":log,"policy_logits":{k:pol.logits[k].tolist() for k in pol.keys}},',
            'json.dump({"space":SPACE,"log":log,"ucb":{"n":{k:pol.n[k].tolist() for k in pol.keys},"s":{k:pol.s[k].tolist() for k in pol.keys},"N":pol.N}},')
p.write_text(t,encoding="utf-8"); import ast; ast.parse(t); assert "pol.logits" not in t; print("logits ref fixed")