from pathlib import Path
p = Path(r"Z:\driver\loop2.py"); t = p.read_text(encoding="utf-8")
# add plateau-driven window rotation
old_decl = "    best = None; rnd = 0"
new_decl = ("    best = None; rnd = 0; stale = 0\n"
            "    WINDOWS = [(0.62, 0.70), (0.68, 0.74), (0.70, 0.78), (0.66, 0.72)]\n"
            "    KINDMIX = [['mean','mean','mean','median'], ['mean','median','median'], ['mean','mean','mean','mean']]\n"
            "    wi = 0; ki = 0")
assert old_decl in t
t = t.replace(old_decl, new_decl, 1)
old_s = ("        kind = rng.choice([\"mean\", \"mean\", \"mean\", \"mean\", \"median\"])\n"
         "        w = round(rng.uniform(0.68, 0.78), 2); a = round(rng.uniform(0.35, 0.52), 2)\n"
         "        k = rng.choice([16, 20, 24, 29])")
new_s = ("        kind = rng.choice(KINDMIX[ki])\n"
         "        lo, hi = WINDOWS[wi]\n"
         "        w = round(rng.uniform(lo, hi), 2); a = round(rng.uniform(0.28, 0.52), 2)\n"
         "        k = rng.choice([12, 16, 20, 24, 29])")
assert old_s in t
t = t.replace(old_s, new_s, 1)
old_upd = "        if best is None or r[\"obj\"] < best[\"obj\"] - 1e-5:\n            best = r"
new_upd = ("        improved = best is None or r[\"obj\"] < best[\"obj\"] - 1e-5\n"
           "        if improved:\n            best = r; stale = 0\n        else:\n            stale += 1\n"
           "            if stale >= 40:\n                wi = (wi + 1) % len(WINDOWS); ki = (ki + 1) % len(KINDMIX); stale = 0\n"
           "                say(\"plateau -> rotate window to w in [%.2f, %.2f], kindmix %d, k-set broadened\" % (WINDOWS[wi][0], WINDOWS[wi][1], ki))")
assert old_upd in t
t = t.replace(old_upd, new_upd, 1)
p.write_text(t, encoding="utf-8")
import py_compile; py_compile.compile(str(p), doraise=True); print("plateau rotation added")
