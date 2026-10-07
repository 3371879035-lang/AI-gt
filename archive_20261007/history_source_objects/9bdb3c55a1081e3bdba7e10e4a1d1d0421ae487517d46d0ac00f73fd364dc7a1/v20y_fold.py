"""v20y_fold: fold-local refit of the V20Y pipeline; exports parents (e,a) so the iron extrapolation
coefficient k can be CV-optimised (iron_k = e0 + k*(a0-e0)) and the V18E time column can be evaluated.
Usage: python v20y_fold.py <fold>"""
import os, sys, json, time
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
V20 = Path(r"Z:\research\v20y_retrain"); sys.path.insert(0, str(V20))
import core, v20y_model as M
Z = Path("Z:/")
DATA = Z/"repro_repo"/"work/v20y_final_20260926"/"data"
FL = {"dev0": "work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json",
      "dev1": "work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json",
      "dev2": "work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"}
OUT = Z/"research/v20y_retrain/folds"; OUT.mkdir(parents=True, exist_ok=True)
if __name__ == "__main__":
    fold = sys.argv[1]; t0 = time.time()
    d = core.read_train(DATA)
    va = np.asarray(json.loads((Z/"repro_repo"/FL[fold]).read_text(encoding="utf-8"))["fold"]["valid"])
    mask = np.ones(len(d), bool); mask[va] = False
    m = M.V20Y().fit(d[mask])
    e, a = m.parents(d.iloc[va])
    iron_true = d["tap_iron"].to_numpy(float)[va]; time_true = d["tap_time_len"].to_numpy(float)[va]
    np.savez_compressed(OUT/("fold_%s.npz" % fold), va=va, e=e, a=a, iron_true=iron_true, time_true=time_true)
    print(fold, "done %.0fs" % (time.time()-t0), "rows", len(va), flush=True)