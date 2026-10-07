from pathlib import Path
p = Path(r"Z:\driver\rally_loop.py"); t = p.read_text(encoding="utf-8")
old = 'r["obj"] = r["sel"] - 60.0*lv'
new = 'r["obj"] = r["sel"] + 60.0*lv   # FIXED: dispersion is a PENALTY (was subtracted -> rewarded dispersion)'
assert old in t
t = t.replace(old, new, 1)
# also seed the loop from the known-good frontier instead of a random walk
t = t.replace('cfgs = [(0.70,0.45,16,"robust"), (0.74,0.45,16,"robust"), (0.70,0.40,20,"mae")]',
              'cfgs = [(0.74,0.45,16,"robust"), (0.70,0.40,20,"robust"), (0.70,0.40,16,"robust"), (0.70,0.35,20,"robust")]')
# narrower mutation band around the frontier (avoid the high-dispersion region)
t = t.replace("w = min(0.78, max(0.66, best[\"w\"] + rng.uniform(-0.03, 0.03)))", "w = min(0.76, max(0.66, best[\"w\"] + rng.uniform(-0.02, 0.02)))")
t = t.replace("a = min(0.60, max(0.30, best[\"a\"] + rng.uniform(-0.07, 0.07)))", "a = min(0.55, max(0.28, best[\"a\"] + rng.uniform(-0.05, 0.05)))")
p.write_text(t, encoding="utf-8")
import py_compile; py_compile.compile(str(p), doraise=True); print("objective fixed: obj = sel + 60*level")
