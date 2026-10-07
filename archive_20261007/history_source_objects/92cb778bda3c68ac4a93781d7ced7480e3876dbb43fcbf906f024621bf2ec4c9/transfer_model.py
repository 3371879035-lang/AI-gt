"""RLHF-style transfer model: learn local->official mapping from the receipts (human/platform feedback),
then score every candidate ticket by PREDICTED OFFICIAL gain instead of local gain."""
import numpy as np, json
from pathlib import Path
# (local dS vs baseline, official dS vs baseline) pairs from our recorded receipts
# baseline = 96.5136 (E235). local values from our dev-fold protocol notes.
pairs=[
    ("E235xmed18110", +0.0029, 96.5144-96.5136),
    ("E235xmed18130", +0.0075, 96.5146-96.5136),
    ("E235xmed18135", +0.0085, 96.5146-96.5136),
    ("E235xmed18140", +0.0093, 96.5145-96.5136),
    ("FINAL_A",       +0.0085, 96.4994-96.5136),
    ("unc_s125_k175", -0.1431, 96.4922-96.5136),
    ("POOL141_REPRO", +0.0177, None),      # not scored (never submitted)
    ("DUO141",        +0.0317, None),
    ("MODEL_BOTH_141",+0.0600, None),
]
rows=[]
for name,loc,off in pairs:
    if off is None: continue
    rows.append((loc,off,name))
X=np.array([[r[0]] for r in rows]); Y=np.array([r[1] for r in rows])
print("receipt pairs (local ΔS, official ΔS):")
for loc,off,name in rows: print("   %-16s local %+.4f  official %+.4f"%(name,loc,off))
# fit: official = a*local + b (robust)
A=np.hstack([X,np.ones_like(X)])
coef,*_=np.linalg.lstsq(A,Y,rcond=None)
print("\nlinear transfer: official ≈ %.3f*local %+.4f   (R2=%.3f)"%(coef[0],coef[1],
      1-((Y-A@coef)**2).sum()/((Y-Y.mean())**2).sum()))
# isotonic-ish: rank correlation
from scipy.stats import spearmanr
print("Spearman(local, official) = %.3f"%spearmanr(X[:,0],Y).correlation)
# predicted official gains for candidates (incl. those never scored)
print("\n=== predicted official ΔS for all candidates ===")
cand=[("E235xmed18110",0.0029),("E235xmed18130",0.0075),("E235xmed18135",0.0085),("E235xmed18140",0.0093),
      ("MODEL_BOTH_141",0.0600),("DUO141",0.0317),("POOL141_REPRO",0.0177),("FINAL_A",0.0085)]
for name,loc in cand:
    pred=coef[0]*loc+coef[1]
    print("   %-16s local %+.4f -> predicted official %+.4f  (score %.4f)"%(name,loc,pred,96.5136+pred))