"""v20y_seed: train a V20Y variant with different seeds (bag_seed / new_cat_seeds), fold models + full.
Saves the V18E time column per fold (for local eval) and the full-data test time column (deployment).
Usage: python v20y_seed.py <variant_index>"""
import os, sys, json, time
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
V20 = Path(r"Z:\research\v20y_retrain"); sys.path.insert(0, str(V20))
Z = Path("Z:/")
import core
DATA = Z/"repro_repo"/"work/v20y_final_20260926"/"data"
OUT = Z/"research/v20ypool"; OUT.mkdir(parents=True, exist_ok=True)
FL = {"dev0": "work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json",
      "dev1": "work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json",
      "dev2": "work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"}
VAR = {
 1: {"bag_seed": 891, "new_cat_seeds": [42,137,271]},          # default (reference)
 2: {"bag_seed": 777, "new_cat_seeds": [7,77,777]},
 3: {"bag_seed": 1234, "new_cat_seeds": [11,101,1001]},
 4: {"bag_seed": 2025, "new_cat_seeds": [5,50,500]},
 5: {"bag_seed": 314, "new_cat_seeds": [13,131,1313]},
 6: {"bag_seed": 1618, "new_cat_seeds": [3,33,333]},
}
if __name__ == "__main__":
    idx = int(sys.argv[1]); import v20y_model as M
    M.CONFIG.update(VAR[idx]); cfgname = "v%d" % idx
    t0 = time.time()
    d = core.read_train(DATA); te = core.read_test(DATA)
    for f in ("dev0","dev1","dev2"):
        out = OUT/("%s__%s.npz" % (cfgname, f))
        if out.exists(): continue
        va = np.asarray(json.loads((Z/"repro_repo"/FL[f]).read_text(encoding="utf-8"))["fold"]["valid"])
        mask = np.ones(len(d), bool); mask[va] = False
        m = M.V20Y().fit(d[mask])
        e, a = m.parents(d.iloc[va])
        np.savez_compressed(out, va=va, e=e, a=a)
    out = OUT/("%s_full.npz" % cfgname)
    if not out.exists():
        m = M.V20Y().fit(d)
        e, a = m.parents(te)
        np.savez_compressed(out, e=e, a=a)
    print(cfgname, "done %.0fs" % (time.time()-t0), flush=True)