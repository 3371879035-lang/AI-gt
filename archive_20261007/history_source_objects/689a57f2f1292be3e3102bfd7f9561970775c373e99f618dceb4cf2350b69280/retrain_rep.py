"""Retrain distribution: 3 independent repeats x 6 seeds -> assemble each -> implied score delta vs frozen.
Appends mean±std to docs/REPRODUCIBILITY.md."""
import sys, json, subprocess, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
PKG = Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据")
DATA = Path(r"Z:\repro_repo\work\v20y_final_20260926\data")
W = Path(r"Z:\research\repro_check"); W.mkdir(parents=True, exist_ok=True)
SEEDS = [260927, 260928, 260931, 260932, 260933, 260934]
MODEL = PKG.parent/"参赛团队编号-模型文件"
with np.load(MODEL/"mdv2_time.npz") as z: mdv2 = z["base_time"].copy()
ref = np.genfromtxt(PKG/"evidence"/"submitted_result.csv", delimiter=",", dtype=None, encoding="utf-8", names=True)
ref_t = np.array([float(x) for x in ref["pred_tap_time_len"]])
mean_t = float(ref_t.mean())
def one(args):
    rep, seed = args
    out = W/("r%d_pred_%d.npz" % (rep, seed))
    if not out.exists():
        subprocess.run([sys.executable, str(PKG/"code"/"train_experts.py"), str(seed), str(out), str(DATA)],
                       capture_output=True, text=True, cwd=str(PKG))
    return rep, seed, out.exists()
jobs = [(rep, s) for rep in range(1, 4) for s in SEEDS]
with ThreadPoolExecutor(max_workers=6) as ex:
    res = list(ex.map(one, jobs))
print("fits done:", sum(1 for _, _, ok in res if ok), "/", len(jobs), flush=True)
rows = []
for rep in range(1, 4):
    if not all((W/("r%d_pred_%d.npz" % (rep, s))).exists() for s in SEEDS): continue
    T = 0.5*mdv2 + 0.5*np.stack([np.load(W/("r%d_pred_%d.npz" % (rep, s)))["pred"][:, 1] for s in SEEDS]).mean(0)
    d = T - ref_t
    dwm = float(np.mean(np.abs(d)))/mean_t
    rows.append({"repeat": rep, "mean_dt": float(np.mean(d)), "mean_abs_dt": float(np.mean(np.abs(d))),
                 "max_abs_dt": float(np.max(np.abs(d))), "implied_dwmape_bound": dwm, "implied_dscore_bound": -50.0*dwm})
(W/"retrain_distribution.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
arr = np.array([r["implied_dscore_bound"] for r in rows])
txt = ("\n\n## 重训波动分布（%d 次重复 × 6 种子）\n" % len(rows) +
       "".join("- 重复 %d：mean|Δt| = %.4f s，max|Δt| = %.4f s，分数影响上界 ≈ %.4f 分\n" % (
           r["repeat"], r["mean_abs_dt"], r["max_abs_dt"], r["implied_dscore_bound"]) for r in rows) +
       "- 汇总：分数影响上界 **均值 %.4f 分 / 标准差 %.4f 分**（n=%d）。\n" % (arr.mean(), arr.std(ddof=1) if len(arr) > 1 else 0.0, len(rows)) +
       "- 说明：上界假设重训偏差与真实误差同向；实际应更小。权威复现路径仍为 `run.py`（逐位一致）。\n")
doc = PKG/"docs"/"REPRODUCIBILITY.md"
doc.write_text(doc.read_text(encoding="utf-8") + txt, encoding="utf-8")
print(txt, flush=True)
