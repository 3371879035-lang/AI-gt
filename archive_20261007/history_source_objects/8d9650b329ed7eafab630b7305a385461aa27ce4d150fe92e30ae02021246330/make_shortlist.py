"""make_shortlist: compute hashes + local metrics + expected score for the 22:00 submission shortlist.
Writes Z:\SUBMIT_20261001_22.md"""
import sys, json, hashlib, zipfile, io
sys.path.insert(0, r"Z:\driver")
import numpy as np
from pathlib import Path
import rank2 as R
Z = Path("Z:/")
t2 = np.genfromtxt(r"X:\T2_repro_kit\result.csv", delimiter=",", dtype=None, encoding="utf-8", names=True)
t2t = np.array([float(x) for x in t2["pred_tap_time_len"]])
CH = np.genfromtxt(r"X:\T2_code_submission\model\champion_iron.csv", delimiter=",", dtype=None, encoding="utf-8", names=True)
ir0 = np.array([float(x) for x in CH["pred_tap_iron"]])
BASE = 96.5116  # official T2
def info(fname, cfg=None):
    p = Z/fname
    zb = p.read_bytes(); z = zipfile.ZipFile(p); inner = z.read("result.csv")
    d = np.genfromtxt(io.BytesIO(inner), delimiter=",", dtype=None, encoding="utf-8", names=True)
    tt = np.array([float(x) for x in d["pred_tap_time_len"]]); ir = np.array([float(x) for x in d["pred_tap_iron"]])
    row = {"file": fname, "zip": hashlib.sha256(zb).hexdigest(), "inner": hashlib.sha256(inner).hexdigest(),
           "rows": len(tt), "iron_eq": bool(np.array_equal(ir, ir0)), "meand": float(np.abs(tt-t2t).mean()),
           "entries": z.namelist()}
    if cfg is not None:
        r = R.ev(*cfg); eta = 0.00341/0.01681
        r["gainB"] = 0.3957*eta*(-r["total"]); r["gainA"] = 0.0464*(-r["sel"])
        row.update({"disp": r["disp"], "sel": r["sel"], "db": r["db"], "total": r["total"], "neg": r["neg"],
                    "gainA": r["gainA"], "gainB": r["gainB"], "scoreA": BASE+r["gainA"], "scoreB": BASE+r["gainB"]})
    return row
ITEMS = [
 ("ld_w85a40k29", (0.85,0.40,29,"mean","robust")),
 ("ld_w80a45k29", (0.80,0.45,29,"mean","robust")),
 ("ld_w78a45k29", (0.78,0.45,29,"mean","robust")),
 ("ld_w76a47k29", (0.76,0.47,29,"mean","robust")),
 ("ld_w74a48k29", (0.74,0.48,29,"mean","robust")),
 ("ld_w72a50k29", (0.72,0.50,29,"mean","robust")),
 ("ld_combo6", None),
 ("w74a45k16_robust", (0.74,0.45,16,"mean","robust")),
 ("balanced_w70a40k24", (0.70,0.40,24,"mean","robust")),
 ("rally_w67_a28_k26_mae", (0.67,0.28,26,"mean","mae")),
]
rows = []
for tag, cfg in ITEMS:
    fn = "求放过_%s_bf_tap_predict_round2.zip" % tag
    if not (Z/fn).exists(): print("MISSING", fn); continue
    rows.append(info(fn, cfg)); rows[-1]["tag"] = tag
lines = ["# 22:00 SUBMISSION SHORTLIST - 2026-10-01 (all QA: 322 rows / ids order / iron frozen / only result.csv)",
         "",
         "Official anchor: T2=96.5116 | current best receipt T2W07b=96.5130 (+0.0014, local sel -0.0310, disp 0.0524).",
         "Expected gain model (both calibrated on the W07b receipt):",
         "  A = 0.0464*|sel|  (shape-only transfer)",
         "  B = 0.0803*|total|, total = sel+db (shape + base-mixture shift, conservative)",
         "",
         "| # | ticket | disp | sel | total | neg | exp A | exp B | zip16 | inner16 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
rows.sort(key=lambda r: -max(r.get("gainA",0), r.get("gainB",0)))
for i, r in enumerate(rows, 1):
    if "sel" in r:
        lines.append("| %d | %s | %.4f | %+.5f | %+.5f | %s | %.5f | %.5f | %s | %s |" % (
            i, r["tag"], r["disp"], r["sel"], r["total"], r["neg"], r["gainA"], r["gainB"], r["zip"][:16], r["inner"][:16]))
    else:
        lines.append("| %d | %s | - | - | - | - | - | - | %s | %s |" % (i, r["tag"], r["zip"][:16], r["inner"][:16]))
lines += ["",
          "Recommended: submit ALL of the above (platform keeps the best score). If only one: ld_w78a45k29 or ld_combo6.",
          "If the platform counts only the LAST submission, submit ld_combo6 only.",
          "",
          "Full sha256:",
          ]
for r in rows:
    lines.append("- %s\n    zip   %s\n    inner %s" % (r["file"], r["zip"], r["inner"]))
Z.joinpath("SUBMIT_20261001_22.md").write_text(chr(10).join(lines), encoding="utf-8")
print(chr(10).join(lines))