import numpy as np, csv
p=r"C:\Users\huani\Desktop\AI+钢铁云\02_研究工程\final_steel_selection\inputs\oof_supplement\Codex2\01_PairedMean_Product_PC\dev0\prediction.npz"
z=np.load(p); q=[str(x) for x in z["query_ids"]]
print("codex query_ids[:5]:",q[:5])
rows=list(csv.DictReader(open(r"Z:\repro_repo\work\v20y_final_20260926\data\train_samples.csv",encoding="utf-8-sig")))
sid=[r["sample_id"] for r in rows]
print("our train sample_id[:5]:",sid[:5])
s=set(sid); print("overlap:",sum(1 for x in q if x in s),"/",len(q))
print("codex-only sample:",q[0],"in ours?",q[0] in s)
import json
pr=json.load(open(r"C:\Users\huani\Desktop\AI+钢铁云\02_研究工程\final_steel_selection\inputs\oof_supplement\reference\protocol.json",encoding="utf-8"))
print("protocol folds keys:", list(pr["folds"].keys()) if isinstance(pr.get("folds"),dict) else type(pr.get("folds")))
fo=pr["folds"]["dev0"] if isinstance(pr.get("folds"),dict) and "dev0" in pr["folds"] else None
if fo: print("  dev0 fold keys:",list(fo.keys()), {k:(len(v) if hasattr(v,'__len__') else v) for k,v in fo.items()})