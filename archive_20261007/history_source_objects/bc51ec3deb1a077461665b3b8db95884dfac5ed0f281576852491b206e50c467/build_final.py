"""FINAL assembly: iron blend (incumbent + honest TabPFN-OOF stack) + chosen time column. Deterministic."""
import sys, json, csv, io, zipfile, hashlib
from pathlib import Path
import numpy as np
Z=Path("Z:/"); D=Path(r"D:\AI+钢铁1"); KIT=Z/"REPRO_KIT_POOL141"; LVL=126.24783052173914
CFG=json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig")) if len(sys.argv)>1 else {"tag":"BEST_FINAL","w_iron":0.20,"iron_variants":["quant_aligned","small_raw"],"time_recipe":"R0_SELF181_median"}
ids=json.loads((KIT/"inputs"/"sample_ids.json").read_text(encoding="utf-8"))
inc_iron=np.array([float(x) for x in (KIT/"inputs"/"e235_iron.txt").read_text(encoding="utf-8").split()])
# ---- iron
cand=[]
for v in CFG["iron_variants"]:
    q=Z/"research"/"iron11"/("i11full_%s.npy"%v)
    assert q.exists(), "missing %s"%q
    a=np.load(str(q)); a=a-(a.mean()-inc_iron.mean()); cand.append(a)
iron_new=(1.0-CFG["w_iron"])*inc_iron+CFG["w_iron"]*np.mean(cand,0)
# ---- time
ST=np.load(str(Z/"research"/"self_time_full.npz"))
def rd(nm):
    p=Z/"research"/"tabpfn"/nm
    a=np.load(str(p)); return a-(a.mean()-LVL)
PART={"p25":rd("tabpfn_full.npy"),"p35":rd("tabpfn35_full.npy"),"pls":rd("tabpfn_lowskew_full.npy")}
def recipe(name):
    med=ST["SELF181_median"]; trim=ST["SELF181_trim0.30"]
    if name=="R0_SELF181_median": return med
    if name=="R0b_SELF181_trim030": return trim
    if name=="R1_DUO141_recipe":
        with np.load(str(KIT/"inputs"/"experts_full_time.npz")) as z: A=z["pool"]
        S=np.sort(A,0); k=int(len(S)*0.15); t=S[k:len(S)-k].mean(0); t=t-(t.mean()-LVL)
        return 0.86*t+0.10*PART["p25"]+0.04*PART["p35"]
    m={"R2_180med+10p25":(0.90,0.10,0.0,0.0),"R3_86med+10p25+4p35":(0.86,0.10,0.04,0.0),
       "R4_90med+6p25+4p35":(0.90,0.06,0.04,0.0),"R5_84med+10p25+6p35":(0.84,0.10,0.06,0.0),
       "R6_90med+10pls":(0.90,0.0,0.0,0.10),"R7_90med+5p25+5p35":(0.90,0.05,0.05,0.0),
       "R8_95med+5p25":(0.95,0.05,0.0,0.0),"R9_88med+7p25+5p35":(0.88,0.07,0.05,0.0)}
    if name in m:
        wm_,w25,w35,wls=m[name]
        return wm_*med+w25*PART["p25"]+w35*PART["p35"]+wls*PART["pls"]
    raise KeyError(name)
time_new=recipe(CFG["time_recipe"]); time_new=time_new-(time_new.mean()-LVL)
csvtxt="sample_id,pred_tap_iron,pred_tap_time_len\n"+"".join("%s,%.10f,%.10f\n"%(s,a,b) for s,a,b in zip(ids,iron_new,time_new))
tag=CFG["tag"]; q=D/("%s_result.csv"%tag); q.write_text(csvtxt,encoding="utf-8",newline="")
z=D/("求放过_%s_bf_tap_predict_round2.zip"%tag)
with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(q,"result.csv")
z2=D/("求放过_%s_verify_bf_tap_predict_round2.zip"%tag)
with zipfile.ZipFile(z2,"w",zipfile.ZIP_DEFLATED) as zf: zf.write(q,"result.csv")
h1=hashlib.sha256(z.read_bytes()).hexdigest(); h2=hashlib.sha256(z2.read_bytes()).hexdigest()
inner=hashlib.sha256(zipfile.ZipFile(z).read("result.csv")).hexdigest()
print("tag=%s  files=%s rows=%d"%(tag,zipfile.ZipFile(z).namelist(),len(ids)))
print("iron: mean %.4f | max|d vs incumbent| %.4f | mean|d| %.4f"%(iron_new.mean(),np.abs(iron_new-inc_iron).max(),np.abs(iron_new-inc_iron).mean()))
print("time: mean %.6f | recipe %s"%(time_new.mean(),CFG["time_recipe"]))
print("zip   sha256",h1); print("inner sha256",inner); print("deterministic:",h1==h2)
print("PATH",z)