import numpy as np, zipfile, io, csv, json
from pathlib import Path
D=Path(r"D:\AI+钢铁1"); KIT=Path(r"Z:\REPRO_KIT_POOL141"); Z=Path("Z:/"); LVL=126.24783052173914
def col(tag,w=2):
    z=zipfile.ZipFile(D/("求放过_%s_bf_tap_predict_round2.zip"%tag))
    rd=list(csv.reader(io.StringIO(z.read("result.csv").decode("utf-8-sig"))))
    return np.array([float(r[w]) for r in rd[1:]])
with np.load(str(KIT/"inputs"/"experts_full_time.npz")) as z: A141=z["pool"]
A40=np.stack([np.load(str(Z/"research"/"poolT"/("t_%d.npy"%s))) for s in range(500001,500041)])
A181=np.vstack([A141,A40])
def al(t): return t-(t.mean()-LVL)
pure={
 "POOL141_mean": al(A141.mean(0)),
 "SELF181_median": al(np.median(A181,0)),
 "SELF181_trim030": al((lambda S:S[int(len(S)*0.30):len(S)-int(len(S)*0.30)].mean(0))(np.sort(A181,0))),
}
p25=np.load(str(Z/"research"/"tabpfn"/"tabpfn_full.npy")); p35=np.load(str(Z/"research"/"tabpfn"/"tabpfn35_full.npy"))
p25=al(p25); p35=al(p35)
S141=np.sort(A141,0); k=int(len(S141)*0.15); t141=al(S141[k:len(S141)-k].mean(0))
with_tab={
 "DUO141_recipe": 0.86*t141+0.10*p25+0.04*p35,
 "BLEND141_W12": al(0.88*A141.mean(0)+0.12*np.load(str(Z/"research"/"tabpfn"/"tabpfn_full.npy"))),
 "W75_141_TABPFN": None,
}
tags=["POOL141_REPRO","DUO141","BLEND141_W12","W75_141_TABPFN","MODEL_BOTH_141","R10","FINAL_A","FINAL_B","FINAL_C"]
print("%-18s %-14s %-14s %s"%("ticket","time==pure?","iron==E235?","verdict"))
E235=np.array([float(x) for x in (KIT/"inputs"/"e235_iron.txt").read_text(encoding="utf-8").split()])
for t in tags:
    tv=col(t); ir=col(t,1)
    pure_hit=[k for k,v in pure.items() if np.abs(v-tv).max()<1e-9]
    if not pure_hit:
        for k,v in with_tab.items():
            if v is not None and np.abs(v-tv).max()<1e-9: pure_hit.append(k+"(含PFN)")
    iron_eq=bool(np.abs(ir-E235).max()==0)
    print("%-18s %-14s %-14s %s"%(t,pure_hit[0] if pure_hit else "UNKNOWN",("byte-identical" if iron_eq else "changed"),
        "零外部权重" if (pure_hit and "PFN" not in pure_hit[0] and iron_eq) else ("含PFN" if (pure_hit and "PFN" in pure_hit[0]) or not iron_eq else "?")))