"""make_newbase_tickets: build the current-environment retrained-expert tickets into DELIVER_22/nb2_current_env."""
import sys, json, shutil
sys.path.insert(0, r"Z:\driver")
from pathlib import Path
import build_newbase as B
Z = Path("Z:/"); OUT = Path(r"D:\AI+钢铁1\DELIVER_22\nb2_current_env"); OUT.mkdir(parents=True, exist_ok=True)
avail = sorted(int(Path(p).stem.split("_")[1]) for p in (Z/"research/newpool2").glob("pred_*_full.npz"))
print("seeds:", len(avail), avail)
CFG = [
    ("nb2_pure", 0.50, 0.00, False),
    ("nb2_p20", 0.50, 0.20, False),
    ("nb2_p30", 0.50, 0.30, False),
    ("nb2_w58a30", 0.58, 0.30, False),
    ("nb2_mix", 0.50, 0.00, True),
]
rows = []
for tag, w, a, mix in CFG:
    ok = B.build(tag, w, a, avail, mix)
    zp = Z/(B.TEAM + "_" + tag + "_bf_tap_predict_round2.zip")
    if ok: shutil.copy2(zp, OUT/zp.name)
    import hashlib
    rows.append((tag, w, a, mix, hashlib.sha256(zp.read_bytes()).hexdigest(), hashlib.sha256((OUT/zp.name).read_bytes()).hexdigest()))
for r in rows: print(r)