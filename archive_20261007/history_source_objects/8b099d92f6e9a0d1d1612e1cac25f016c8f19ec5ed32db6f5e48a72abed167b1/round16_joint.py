"""Round16: fixed joint iron/time representation probe, local-only."""
from pathlib import Path
import json, numpy as np

SRC=Path(r"D:\AI+钢铁\work\repro\overnight.py")
head=SRC.read_text(encoding="utf-8").split("T0 = time.time()")[0]
ns={"__name__":"round16_joint"}
exec(compile(head,str(SRC),"exec"),ns)
ROOT=Path(r"D:\AI+钢铁\research\overnight_20260929")
OUT=ROOT/"round16_joint.json"
FOLDS=("dev0","dev1","dev2")
SEEDS=(260947,260948)
BASE_MEMBERS=[("base",s) for s in (260927,260928,260931,260932,260933,260934)]
BASE_RECIPE=ns["BASE"]
def cfg16(tag):
    r=json.loads(json.dumps(BASE_RECIPE))
    r["target_scope"]="both"
    r["mode"]="median_mae"
    r["depth"]=2
    r["width"]=32 if tag=="joint32" else 20
    r["backbone"]="additive"
    r["pair_names"]=json.loads(json.dumps(ns["P0"]))
    return r
ns["cfg"]=cfg16
CONFIG=("joint32","joint20")
ns["say"]("ROUND16 start configs=%s seeds=%s workers=%s comparison=LOCAL_BASE6_ONLY"%(CONFIG,SEEDS,ns["WORKERS"]))
ok,bad=ns["ensure_pool"](CONFIG,SEEDS,folds=FOLDS)
ns["say"]("ROUND16 fits ok=%d bad=%d"%(ok,bad))
if bad: raise RuntimeError("Round16 fit failures: %d"%bad)
rows=[]
for fold in FOLDS:
    y=np.asarray(ns["Y"][ns["FOLDS"][fold][1]][:,1],dtype=float)
    parent=ns["pred_of"](BASE_MEMBERS,fold)
    pe=np.abs(y-parent)
    for tag in CONFIG:
        members=BASE_MEMBERS+[(tag,s) for s in SEEDS]
        pred=ns["pred_of"](members,fold)
        e=np.abs(y-pred)
        rows.append({"fold":fold,"candidate":f"base6_plus_{tag}_fresh2","score_delta_vs_base6":float(50*(pe.sum()-e.sum())/np.abs(y).sum()),"mae_delta_vs_base6":float(e.mean()-pe.mean()),"parent_time_wmape":float(pe.sum()/np.abs(y).sum()),"candidate_time_wmape":float(e.sum()/np.abs(y).sum()),"finite":bool(np.isfinite(pred).all()),"positive":bool((pred>0).all()),"count":int(pred.size)})
summary={}
for tag in CONFIG:
    rr=[r for r in rows if r["candidate"]==f"base6_plus_{tag}_fresh2"]
    ds=[r["score_delta_vs_base6"] for r in rr]
    summary[tag]={"fold_deltas":ds,"mean":float(np.mean(ds)),"all_fold_positive":bool(all(d>0 for d in ds)),"valid":bool(all(r["finite"] and r["positive"] for r in rr))}
result={"round":16,"proposal":str(ROOT/"ROUND16_PROPOSAL.json"),"comparison_boundary":"LOCAL ONLY: exact held-out development-fold Time WMAPE deltas versus frozen T2 base6; never official score.","rows":rows,"summary":summary,"no_zip":True,"no_test_labels":True,"no_official_score":True,"no_rl":True}
OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
for r in rows: ns["say"]("ROUND16 %s %s score_delta=%+.9f mae_delta=%+.9f"%(r["fold"],r["candidate"],r["score_delta_vs_base6"],r["mae_delta_vs_base6"]))
ns["say"]("ROUND16 done; no candidate ZIP created")
