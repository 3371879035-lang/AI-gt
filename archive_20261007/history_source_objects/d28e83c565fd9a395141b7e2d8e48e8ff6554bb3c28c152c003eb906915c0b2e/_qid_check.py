import numpy as np, os
p=r"C:\Users\huani\Desktop\AI+钢铁云\02_研究工程\final_steel_selection\inputs\oof_supplement\Codex2\01_PairedMean_Product_PC\dev0\prediction.npz"
z=np.load(p)
q=z["query_ids"]
print("query_ids dtype",q.dtype,"first10",q[:10],"min",q.min(),"max",q.max(),"len",len(q))
print("prediction[:5]",z["prediction"][:5])
print("parent[:5]",z["parent"][:5])
for f in ("dev1","dev2"):
    zz=np.load(p.replace("dev0",f)); print(f, zz["query_ids"].dtype, zz["query_ids"][:5], len(zz["query_ids"]))
import csv
r=list(csv.reader(open(r"C:\Users\huani\Desktop\AI+钢铁云\02_研究工程\final_steel_selection\inputs\oof_supplement\reference\dataset_index_to_sample_id.csv",encoding="utf-8-sig")))
print("dataset_index_to_sample_id header:",r[0],"n",len(r)-1,"first",r[1] if len(r)>1 else None)