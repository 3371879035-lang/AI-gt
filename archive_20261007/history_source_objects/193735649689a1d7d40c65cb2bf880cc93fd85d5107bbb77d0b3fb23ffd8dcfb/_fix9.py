from pathlib import Path
p=Path(r"Z:\GPU_KIT\replay_rsi.py"); t=p.read_text(encoding="utf-8")
t=t.replace("return max(avail,key=lambda b:max(x['reward'] for x in by[b][:idx[b]]))",
            "def sc(b):\n        h=[x['reward'] for x in by[b][:idx[b]]]\n        return max(h) if h else -9e9\n    return max(avail,key=sc)")
t=t.replace("        if len(h)<2: return h[-1] if h else -9e9","        if len(h)==0: return -9e9\n        if len(h)<2: return h[-1]")
p.write_text(t,encoding="utf-8")
import ast; ast.parse(t); print("policy guards fixed")