"""train_m_full: train the FULL-data model for a loop8 variant mNNNN (config parsed from loop8.out.txt)."""
import os, sys, json, importlib.util, re, time
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
Z = Path("Z:/"); CODE = Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code")
DATA = Z/"repro_repo"/"work/v20y_final_20260926"/"data"; OUT = Z/"research/newpool4"
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    sys.modules[n] = m; s.loader.exec_module(m); return m
D = load("distm", CODE/"distribution.py"); core = load("diom", CODE/"data_io.py")
BASE = json.loads((CODE/"recipe.json").read_text(encoding="utf-8"))
tr = core.read_train(DATA); te = core.read_test(DATA)
x = tr[core.ALL_FEATURES].to_numpy(float); y = tr[["tap_iron","tap_time_len"]].to_numpy(float)
xe = te[core.ALL_FEATURES].to_numpy(float)
if __name__ == "__main__":
    name = sys.argv[1]; it = int(name[1:])
    txt = (Z/"logs/loop8.out.txt").read_text(encoding="utf-8")
    m = re.search(r"it%d (\{.*?\}) blend25" % it, txt)
    knobs = json.loads(m.group(1).replace("'", '"'))
    cfg = dict(BASE); cfg.update(knobs); seed = 280000 + it
    out = OUT/("pred_%s_full.npz" % name)
    if out.exists(): print("cached", out.name); sys.exit(0)
    pred, meta = D.fit_predict(cfg, x, y, xe, seed=seed, feature_names=core.ALL_FEATURES)
    np.savez_compressed(out, pred=pred, selected_epochs=np.array(meta["selected_epochs"]))
    print(name, "full trained", cfg, "epochs", meta["selected_epochs"], flush=True)