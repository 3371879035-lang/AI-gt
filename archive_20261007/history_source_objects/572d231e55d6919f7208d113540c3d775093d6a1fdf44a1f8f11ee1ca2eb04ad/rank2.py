"""rank2: two-receipt calibration on the pool-augmentation family.
  A) gain_A = 0.0464 * |sel|                    (slope anchored on W07b receipt, READY style)
  B) gain_B = 0.3957 * eta * |total|, total = sel + delta_base(w), where delta_base is the local
     MAE penalty of Pw vs P_0.5 (T2 mixture) measured on the SAME validation folds; eta is fixed so
     that the W07b recipe reproduces its official dMAE of -0.00341 s.
Also prints db (delta_base) per config so the w-shift penalty is explicit."""
import sys, json
sys.path.insert(0, r"Z:\driver")
import verified_eval as VE
import numpy as np
from pathlib import Path
MT = 126.3738
MS, M6, MEM, MDV, PARTS = VE._build()
y = VE.y; SUB = VE.SUB

def ev(w, a, k, kind, crit):
    P = w*MDV + (1-w)*M6
    P05 = 0.5*MDV + 0.5*M6
    b = {1: [], 2: [], 3: []}; db = {1: [], 2: [], 3: []}; disp = 0.0
    for bucket, va, tr in PARTS:
        if crit == "robust":
            parts = np.array_split(np.arange(tr.sum()), 3)
            r = np.abs(MEM[:, tr]-y[SUB][tr])
            worst = np.max([r[:, p].mean(1) for p in parts], axis=0)
            pick = np.argsort(worst)[:k]
        else:
            sc = np.abs(MEM[:, tr]-y[SUB][tr]).mean(1)
            pick = np.argsort(sc)[:k]
        agg = MEM[pick].mean(0) if kind == "mean" else np.median(MEM[pick], 0)
        pred = (1-a)*P + a*agg
        pred = pred - float(np.mean(pred[tr]-P[tr]))
        disp = max(disp, abs(float(np.mean(pred[va]-P[va]))))
        b[bucket].append(float((np.abs(y[SUB][va]-pred[va]) - np.abs(y[SUB][va]-P[va])).mean()))
        db[bucket].append(float((np.abs(y[SUB][va]-P[va]) - np.abs(y[SUB][va]-P05[va])).mean()))
    out = {"w": w, "a": a, "k": k, "kind": kind, "crit": crit, "disp": disp,
           "sel": float(np.mean(b[1])), "conf": float(np.mean(b[2])), "test": float(np.mean(b[3])),
           "db": float(np.mean(db[1])), "db_conf": float(np.mean(db[2])), "db_test": float(np.mean(db[3]))}
    out["neg"] = "%d/%d/%d" % (sum(1 for x in b[1] if x < 0), sum(1 for x in b[2] if x < 0), sum(1 for x in b[3] if x < 0))
    out["total"] = out["sel"] + out["db"]; out["total_test"] = out["test"] + out["db_test"]
    out["gainA"] = 0.0464*(-out["sel"])
    return out

if __name__ == "__main__":
    w07 = ev(0.70, 0.50, 16, "mean", "mae")
    print("W07b local: sel %+.5f db %+.5f total %+.5f disp %.4f neg %s" % (w07["sel"], w07["db"], w07["total"], w07["disp"], w07["neg"]))
    eta = 0.00341/max(1e-9, -w07["total"])
    print("eta = %.4f (so gain_B = %.4f per local second of total)" % (eta, 0.3957*eta))
    rows = []
    p = Path(r"Z:\research\loop2_ledger.jsonl")
    for ln in p.read_text(encoding="utf-8").splitlines():
        try: r = json.loads(ln)
        except Exception: continue
        rows.append((r["w"], r["a"], r["k"], r["kind"], "robust"))
    out = []
    seen = set()
    for w, a, k, kind, crit in rows:
        key = (w, a, k, kind, crit)
        if key in seen: continue
        seen.add(key)
        r = ev(w, a, k, kind, crit); r["gainB"] = 0.3957*eta*(-r["total"])
        out.append(r)
    for label, cfgs in (("TRUSTED", [(0.74,0.45,16,"mean","robust"),(0.70,0.40,24,"mean","robust"),(0.67,0.28,26,"mean","mae")]),
                        ("TOPLEDGER", None)):
        pass
    trusted = [(0.74,0.45,16,"mean","robust"),(0.70,0.40,24,"mean","robust"),(0.67,0.28,26,"mean","mae")]
    for c in trusted:
        if c in seen: continue
        r = ev(*c); r["gainB"] = 0.3957*eta*(-r["total"]); out.append(r)
    adm = [r for r in out if r["disp"] <= 0.052 and all(int(x) >= 9 for x in r["neg"].split("/"))
           and abs(r["conf"]-r["sel"]) <= 0.004 and abs(r["test"]-r["sel"]) <= 0.004]
    adm.sort(key=lambda r: -(r["gainA"]+r["gainB"])/2)
    print("%d configs, %d admissible; top 20 by mean(gainA,gainB):" % (len(out), len(adm)))
    print("%-28s %7s %9s %9s %9s %8s %8s %8s" % ("arm", "disp", "sel", "db", "total", "gainA", "gainB", "mean"))
    for r in adm[:20]:
        print("w%.2f_a%.2f_k%d_%s_%s disp %.4f sel %+.5f db %+.5f tot %+.5f A %.5f B %.5f m %.5f" % (
            r["w"], r["a"], r["k"], r["kind"], r["crit"], r["disp"], r["sel"], r["db"], r["total"], r["gainA"], r["gainB"], (r["gainA"]+r["gainB"])/2))
    json.dump(adm, open(r"Z:\research\dense5_rank.json", "w", encoding="utf-8"), ensure_ascii=False)