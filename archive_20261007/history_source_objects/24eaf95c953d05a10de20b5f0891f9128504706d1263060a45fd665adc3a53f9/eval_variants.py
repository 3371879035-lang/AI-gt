"""eval_variants: fold-space evaluation of the recipe variants (newpool3) alone and blended with the
17-seed retrained base (NEWM6). Prints MAE vs y on SUB; picks the best blend."""
import sys, glob
sys.path.insert(0, r"Z:\driver")
import numpy as np
import newbase_eval as NE
Z = __import__("pathlib").Path("Z:/")
y = NE.yb; NEWM6 = NE.NEWM6
FL = ("dev0", "dev1", "dev2")
FO = NE.FO; FC = NE.FC; POS = NE.POS; SUB = NE.SUB
def row_variant(name):
    d = {}
    for f in FL:
        p = Z/"research/newpool3/pool"/("%s__%d__%s.npz" % (name, 270000 + sorted(VARLIST).index(name) + 1, f))
        if not p.exists(): return None
        with np.load(p) as z: a = z["time"]
        if len(a) != len(FO[f]): return None
        d[f] = a
    return NE.fa(d)
VARLIST = ["v_w24","v_w32","v_d3","v_lr5","v_aux35","v_q05","v_addi","v_bs128","v_ep500","v_if8"]
if __name__ == "__main__":
    print("NEWM6 MAE %.4f" % np.abs(y-NEWM6).mean())
    rows = {}
    for n in VARLIST:
        r = row_variant(n)
        if r is None: print(n, "missing"); continue
        rows[n] = r
        m = np.abs(y-r).mean()
        print("%-8s MAE %.4f  blend25 %.4f  blend50 %.4f  blend75 %.4f" % (
            n, m, np.abs(y-(0.75*NEWM6+0.25*r)).mean(), np.abs(y-(0.5*NEWM6+0.5*r)).mean(), np.abs(y-(0.25*NEWM6+0.75*r)).mean()))
    if rows:
        allv = np.mean(np.stack(list(rows.values())), 0)
        print("all-variants mean MAE %.4f | NEWM6+allv50 %.4f | NEWM6+allv25 %.4f" % (
            np.abs(y-allv).mean(), np.abs(y-(0.5*NEWM6+0.5*allv)).mean(), np.abs(y-(0.75*NEWM6+0.25*allv)).mean()))