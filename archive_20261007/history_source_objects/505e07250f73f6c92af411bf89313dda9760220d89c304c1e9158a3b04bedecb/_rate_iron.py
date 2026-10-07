import numpy as np, json, csv
from pathlib import Path
Z=Path("Z:/")
with (Z/"repro_repo/work/v20y_final_20260926/data/train_samples.csv").open(encoding="utf-8-sig",newline="") as fh:
    Y=np.array([[float(r["tap_iron"]),float(r["tap_time_len"])] for r in csv.DictReader(fh)])
F={f:np.asarray(json.loads((Z/"repro_repo"/s).read_text(encoding="utf-8"))["fold"]["valid"])
   for f,s in (("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),
               ("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),
               ("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json"))}
P=np.load(str(Z/"research/iron_w07_oof.npy"))[:,0]
# codex recorded wmape_iron per fold (true parent)
rec={"dev0":0.03770011018077062,"dev1":0.0374253507611979,"dev2":0.03703476833794555}
print("fold   sum|y|(iron)   our-recomputed   codex-recorded   match")
S={}
for f in F:
    va=F[f]; s=float(np.abs(Y[va,0]).sum()); S[f]=s
    w=float(np.abs(P[va]-Y[va,0]).sum()/s)
    print("%-6s %12.1f   %.10f   %.10f   %s"%(f,s,w,rec[f],abs(w-rec[f])<1e-12))
print("\nironT (MODEL_BOTH_141 iron) vs incumbent -> score arithmetic (50*dWMAPE):")
tot=0.0
for f in F:
    va=F[f]; dMAE=float(np.abs(np.load(r"Z:\research\ironT\iron_%s.npy"%f)-Y[va,0]).mean()-np.abs(P[va]-Y[va,0]).mean())
    dW=dMAE*len(va)/S[f]; tot+=50*(0-dW)
    print("  %-6s dMAE %+.4f s -> dWMAPE %+.6f -> score %+.4f pts"%(f,dMAE,dW,50*(0-dW)))
print("  mean iron swap effect: %+.4f pts"%(-tot/3))