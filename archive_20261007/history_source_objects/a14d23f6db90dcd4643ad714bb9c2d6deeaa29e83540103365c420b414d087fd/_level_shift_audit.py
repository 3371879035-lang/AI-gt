import numpy as np, csv, io, zipfile, os
def load(p):
    if p.lower().endswith(".zip"):
        with zipfile.ZipFile(p) as z: raw=z.read("result.csv").decode("utf-8-sig")
    else:
        raw=open(p,encoding="utf-8-sig").read()
    r=list(csv.reader(io.StringIO(raw)))[1:]
    return [x[0] for x in r], np.array([float(x[1]) for x in r]), np.array([float(x[2]) for x in r])
T2 = load(r"D:\AI+钢铁\T2_repro_kit\result.csv")
C = [
 ("ProductAugmented", r"Z:\repro_repo\work\structural_dream_20260927_r03_submission\submission\求放过_ProductAugmented_322_submission.zip", 0.034810),
 ("T5_A4_final",      r"Z:\T5_A4_final_322_submission.zip", 0.034732),
 ("T5_union29",       r"Z:\求放过_T5_union29_322_submission.zip", 0.034763),
 ("T5_union29med",    r"Z:\求放过_T5_union29med_322_submission.zip", 0.034789),
 ("W07b (T2W07b)",    r"Z:\求放过_T2W07b_bf_tap_predict_round2.zip", 0.034684),
 ("ironk3.5xW07b",    r"Z:\求放过_ironk3.5_x_T2W07b_bf_tap_predict_round2.zip", 0.034684),
 ("C063_Bilinear",    r"D:\AI+钢铁2\releases\recommended_five_20261001\01_C063_Bilinear\求放过_bf_tap_predict_round2.zip", 0.034791),
 ("E235 (best)",      r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\求放过_bf_tap_predict_round2.zip", 0.034671),
 ("E217",             r"D:\AI+钢铁2\research\20261002_until22\user_requested_more_candidates\packages\E217_CorrectedPooledControl\求放过_bf_tap_predict_round2.zip", 0.034776),
 ("unc_s125_k175",    r"Z:\DELIVER_22\unc_greedy\求放过_unc_s125_k175_bf_tap_predict_round2.zip", 0.035090),
]
Tw = 0.034711
rows=[]
for name,p,w in C:
    if not os.path.exists(p): print("MISSING", name, p); continue
    ids,ir,tm=load(p)
    assert ids==T2[0] or name.startswith(("Product","T5")), name
    d = tm - T2[2]
    dw = w - Tw
    rows.append((name, float(d.mean()), float(np.abs(d).mean()), float(np.sqrt((d**2).mean())), float(np.abs(d).max()), dw, -50.0*dw))
print("%-16s %9s %9s %9s %8s %11s %9s" % ("candidate","meanD(s)","mean|D|","rmsD","max|D|","d_WMAPE","d_score"))
for r_ in rows: print("%-16s %+9.4f %9.4f %9.4f %8.3f %+11.6f %+9.4f" % r_)
xs=np.array([abs(r_[1]) for r_ in rows]); ys=np.array([r_[6] for r_ in rows]); zs=np.array([r_[3] for r_ in rows])
print("\ncorr |mean shift| vs official dscore : %.3f" % np.corrcoef(xs,ys)[0,1])
print("corr rms-dev vs official dscore       : %.3f" % np.corrcoef(zs,ys)[0,1])
print("\nV-law (dW=0.001055*|mean shift|) test on today's points:")
for name,mn,ma,rms,mx,dw,ds in rows:
    pred=0.001055*abs(mn); print("  %-16s |shift|=%7.4f V-law dscore %+7.4f | actual %+7.4f | resid %+7.4f" % (name,abs(mn),-50*pred,ds,ds+50*pred))
