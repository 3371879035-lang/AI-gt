import numpy as np, json, os
from pathlib import Path
ROOT=Path(r"D:\AI+钢铁2\research\20261002_until22")
ours={f:set(np.asarray(json.loads(Path("Z:/repro_repo",src).read_text(encoding="utf-8"))["fold"]["valid"]).tolist())
      for f,src in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
                    ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
                    ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
print("=== parents_w07 dev blocks vs our folds ===")
for i in range(3):
    d=ROOT/("data/parents_w07/dev%d"%i)
    print(" exists:",d.exists(), (d/"predictions.npz").exists())
    if (d/"predictions.npz").exists():
        with np.load(str(d/"predictions.npz")) as p:
            va=p["valid_idx"]; vp=p["valid_pred"]; tr=p["train_idx"]
            print("  dev%d valid=%d train=%d pred=%s"%(i,len(va),len(tr),vp.shape))
            for f in ours:
                print("    vs %s: overlap %d / %d"%(f,len(set(va.tolist())&ours[f]),len(va)))
z=np.load(str(Path(r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\MODEL_REPRODUCTION\evidence\full_training_row_excluding_baseline.npz")))
print("full OOF parent:",{k:z[k].shape for k in z.files})
P=z["parent"]
print("finite:",np.isfinite(P).all(),"iron mean %.3f time mean %.3f"%(P[:,0].mean(),P[:,1].mean()))
np.save(r"Z:\research\iron_w07_oof.npy",P)
print("saved Z:\\research\\iron_w07_oof.npy")