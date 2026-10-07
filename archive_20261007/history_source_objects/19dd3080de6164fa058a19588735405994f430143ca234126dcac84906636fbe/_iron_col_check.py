import numpy as np, glob, os, csv, zipfile, io
champ=np.genfromtxt(r"Z:\research\lineUnion\T5_union29_kit\model\champion_iron.csv",delimiter=",",names=True,encoding="utf-8")
ch=np.array([float(x) for x in champ["pred_tap_iron"]])
print("champion iron col: n=%d mean %.2f sd %.2f" % (len(ch), ch.mean(), ch.std()))
for d in ["cfgpool","newpool2","newpool3","newpool4","xpool","rndpool"]:
    fs=sorted(glob.glob(os.path.join(r"Z:\research",d,"pred_*_full.npz")))
    if not fs: continue
    diffs=[]
    for f in fs[:60]:
        z=np.load(f); p=z["pred"][:,0]
        if len(p)==len(ch): diffs.append(np.abs(p-ch).mean())
    print("%-9s n=%3d  mean|d iron| vs champion: mean %.4f  max %.4f" % (d,len(diffs),np.mean(diffs),np.max(diffs)))