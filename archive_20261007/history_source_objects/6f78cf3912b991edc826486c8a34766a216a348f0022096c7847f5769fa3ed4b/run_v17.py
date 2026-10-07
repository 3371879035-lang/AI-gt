"""Run the real V17 lineage (bagged joint latent IMQ) in place, then compare its 322-row iron column with the
current champion iron (ProductAugmented/V20Y) to see whether the two are complementary."""
import subprocess, sys, json
from pathlib import Path
import numpy as np
V17 = Path(r"D:\AI+钢铁\work\v17_bagged_latent_20260925\final_repro")
DATA = Path(r"Z:\repro_repo\work\round2_v2_20260922_96.2534\data")
MODEL = Path(r"Z:\research\v17_models"); MODEL.mkdir(parents=True, exist_ok=True)
OUT = Path(r"Z:\research\v17_result.csv")
for p in (MODEL/"pipeline.joblib",):
    if p.exists(): p.unlink()
r1 = subprocess.run([sys.executable, str(V17/"train.py"), "--data-dir", str(DATA), "--model-dir", str(MODEL)],
                    capture_output=True, text=True, cwd=str(V17))
print("TRAIN rc=%d" % r1.returncode, flush=True)
print((r1.stdout or "")[-500:], (r1.stderr or "")[-500:], flush=True)
if (MODEL/"pipeline.joblib").exists():
    r2 = subprocess.run([sys.executable, str(V17/"predict.py"), "--data-dir", str(DATA), "--model-dir", str(MODEL), "--output", str(OUT)],
                        capture_output=True, text=True, cwd=str(V17))
    print("PREDICT rc=%d" % r2.returncode, (r2.stdout or "")[-300:], (r2.stderr or "")[-300:], flush=True)
if OUT.exists():
    v17 = np.genfromtxt(OUT, delimiter=",", dtype=None, encoding="utf-8", names=True)
    iron17 = np.array([float(x) for x in v17["pred_tap_iron"]]); time17 = np.array([float(x) for x in v17["pred_tap_time_len"]])
    ch = np.genfromtxt(r"D:\AI+钢铁\T2_repro_kit\champion\ProductAugmented_322_result.csv", delimiter=",", dtype=None, encoding="utf-8", names=True)
    iron_ch = np.array([float(x) for x in ch["pred_tap_iron"]])
    t2 = np.genfromtxt(r"D:\AI+钢铁\T2_repro_kit\result.csv", delimiter=",", dtype=None, encoding="utf-8", names=True)
    iron_t2 = np.array([float(x) for x in t2["pred_tap_iron"]])
    print("V17 iron vs champion iron: corr=%.4f  mean|d|=%.3f  max|d|=%.3f" % (
        float(np.corrcoef(iron17, iron_ch)[0,1]), float(np.mean(np.abs(iron17-iron_ch))), float(np.max(np.abs(iron17-iron_ch)))), flush=True)
    print("V17 iron vs T2 iron      : corr=%.4f  mean|d|=%.3f" % (
        float(np.corrcoef(iron17, iron_t2)[0,1]), float(np.mean(np.abs(iron17-iron_t2)))), flush=True)
    print("V17 time mean=%.3f  |  champion time mean=%.3f" % (float(time17.mean()), float(np.array([float(x) for x in t2["pred_tap_time_len"]]).mean())), flush=True)
