# Predicted official scores via the official formula  Score = 100*(1 - 0.5*W_iron - 0.5*W_time)
W_IRON = 0.035057          # every ticket keeps the iron column byte-identical -> deterministic
W_TIME_T2 = 0.034711       # official time WMAPE of T2
SCORE_T2  = 100*(1-0.5*(W_IRON+W_TIME_T2))
W_E235, S_E235 = 0.034671, 96.5136
SCALE = 126.3738           # seconds of MAE per unit WMAPE (calibrated from receipts)
tix = [
 ("W75",   -0.0253, 0.166),
 ("HALF",  -0.0429, 0.332),
 ("SPOUT", -0.0557, 0.467),
 ("W25",   -0.0489, 0.497),
 ("POOL",  -0.0435, 0.663),
 ("COMPL", -0.0575, 0.685),
]
print("anchors: T2 %.4f (time %.6f) | E235 %.4f (time %.6f) | scale %.1f s per WMAPE" % (SCORE_T2, W_TIME_T2, S_E235, W_E235, SCALE))
print()
print("%-6s %8s %6s | %-28s | %s" % ("ticket","dMAE_loc","rms","predicted official score (transfer t)","delta vs E235"))
for name, dm, rms in tix:
    dw = dm/SCALE
    row=[]
    for t in (0.0,0.2,0.5,1.0):
        wt = W_TIME_T2 + t*dw
        s  = 100*(1-0.5*(W_IRON+wt))
        row.append("%.4f" % s)
    ds = [( (100*(1-0.5*(W_IRON+W_TIME_T2+t*dw))) - S_E235) for t in (0.0,0.2,0.5,1.0)]
    print("%-6s %+8.4f %6.3f | t=0:%s t=0.2:%s t=0.5:%s t=1:%s | %+.4f %+.4f %+.4f %+.4f" % (
        name, dm, rms, row[0], row[1], row[2], row[3], ds[0], ds[1], ds[2], ds[3]))
print()
print("historical transfer ratios measured officially: W07b 0.20 | E235 ~1.0 (tiny delta) | union29/med, A4, unc: NEGATIVE (0/4 at |dMAE|>=0.025 s) | C063: no local gain -> -0.0040")
print("=> honest band per ticket = [t=0 outcome minus risk tail, t=0.5 outcome]; the 1.0 column is the ceiling, not the expectation.")