from pathlib import Path
p = Path(r"Z:\driver\rsi_loop.py"); t = p.read_text(encoding="utf-8")
old = "        v = NE.fa(arrays)\n        d, mx = cand_metric(v)"
new = ("        v = NE.fa(arrays)\n"
       "        try:\n"
       "            np.savez_compressed(POOL/(\"it%04d.npz\" % it), **{(\"f_\"+k): np.asarray(vv,float) for k, vv in arrays.items()})\n"
       "        except Exception:\n"
       "            pass\n"
       "        d, mx = cand_metric(v)")
if old in t:
    p.write_text(t.replace(old, new, 1), encoding="utf-8"); print("patched fold saving")
else:
    print("anchor missing")
import ast; ast.parse(p.read_text(encoding="utf-8")); print("syntax ok")