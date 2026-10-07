import numpy as np, json, glob, os
base=r"C:\Users\huani\Desktop\AI+钢铁云\02_研究工程\final_steel_selection\inputs\oof_supplement"
ref=os.path.join(base,"reference","protocol.json")
print("tree:")
for p in sorted(glob.glob(base+r"\**\*",recursive=True)):
    if os.path.isfile(p): print("  ",os.path.relpath(p,base), os.path.getsize(p))
z=np.load(os.path.join(base,"Codex2","01_PairedMean_Product_PC","dev0","prediction.npz"))
print("sample keys:",z.files,[z[k].shape for k in z.files])
pr=json.load(open(ref,encoding="utf-8"))
print("protocol top keys:", list(pr.keys())[:12])
for k in list(pr.keys())[:6]:
    v=pr[k]
    print("  ",k, (v if isinstance(v,(int,float,str)) else (list(v.keys())[:8] if isinstance(v,dict) else (len(v) if hasattr(v,'__len__') else v))))