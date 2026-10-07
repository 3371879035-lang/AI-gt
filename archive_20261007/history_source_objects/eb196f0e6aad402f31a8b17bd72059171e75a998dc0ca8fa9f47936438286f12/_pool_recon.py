import numpy as np, glob, os
base=r"Z:\research"
for d in ["cfgpool","newpool","newpool2","newpool3","newpool4","newpool5","newpool6","xpool","v20ypool","rndpool"]:
    p=os.path.join(base,d)
    fs=glob.glob(os.path.join(p,"**","*.npz"),recursive=True)
    sub=[f for f in fs if "full" not in os.path.basename(f)]
    print("%-9s total_npz=%4d non-full=%4d" % (d,len(fs),len(sub)))
    for f in sub[:2]+[g for g in fs if "full" in os.path.basename(g)][:1]:
        try:
            z=np.load(f); print("    %-40s %s %s" % (os.path.basename(f), z.files, [z[k].shape for k in z.files]))
        except Exception as e: print("    ",os.path.basename(f),"ERR",e)