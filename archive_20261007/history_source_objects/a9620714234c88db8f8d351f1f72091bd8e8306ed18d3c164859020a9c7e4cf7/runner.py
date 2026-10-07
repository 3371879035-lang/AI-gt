"""Fit-only v20 structural replay runner.

The runner is deliberately diagnostic: it produces per-fold local gains and
never opens query/test targets.  A later nested-O​​OF gate is required before
any deployment or submission decision.
"""
from __future__ import annotations
import argparse, hashlib, json, os, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve(); sys.path.insert(0,str(HERE))
from structural_core import train_candidate
from controller import StructuralController, corrected_wmape, STATUS

REQ={"schema","X_fit","y_fit","parent_fit_oof","fold_train_0","fold_hold_0","fold_train_1","fold_hold_1","fold_train_2","fold_hold_2"}
OPT={"X_query","parent_query"}

def load_capsule(path):
    p=Path(path); z=np.load(p,allow_pickle=False); fields=set(z.files)
    if not REQ.issubset(fields) or fields-REQ-OPT: raise ValueError({"unexpected":sorted(fields-REQ-OPT)})
    schema=str(z["schema"].reshape(-1)[0]);
    if schema not in {"strict_projection_v18","strict_projection_capsule_v18"}: raise ValueError("schema")
    X=np.asarray(z["X_fit"],np.float32); y=np.asarray(z["y_fit"],np.float32); par=np.asarray(z["parent_fit_oof"],np.float32)
    if X.ndim!=2 or X.shape[1]!=22 or y.shape!=(len(X),2) or par.shape!=y.shape: raise ValueError("fit shape")
    folds=[]
    for i in range(3):
        tr=np.asarray(z[f"fold_train_{i}"],np.int64); ho=np.asarray(z[f"fold_hold_{i}"],np.int64)
        if len(tr)==0 or len(ho)==0 or set(tr.tolist())&set(ho.tolist()): raise ValueError("fold")
        if min(tr)<0 or max(tr)>=len(X) or min(ho)<0 or max(ho)>=len(X): raise ValueError("fold bounds")
        folds.append((tr,ho))
    forbidden={k.lower() for k in fields}&{"y_query","query_y","y_outer","outer_y","test_y"}
    if forbidden: raise ValueError("forbidden target field")
    return {"X":X,"y":y,"parent":par,"folds":folds,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()}

def _job(arg):
    action,X,y,parent,tr,ho,seed,outdir=arg
    os.environ["OMP_NUM_THREADS"]="2"; os.environ["MKL_NUM_THREADS"]="2"
    try:
        r=train_candidate(action["spec"],X[tr],y[tr],parent[tr],X[ho],parent[ho],int(seed),outdir)
        pred=np.asarray(r["pred"],np.float64); cand=corrected_wmape(pred,y[ho]); par=corrected_wmape(parent[ho],y[ho]); gain=par-cand
        return {"status":STATUS,"observed":True,"action_id":action["action_id"],"state_before":action["state_before"],"segment":action["segment"],"fold":int(seed),"candidate_wmape":cand.tolist(),"parent_wmape":par.tolist(),"gain":gain.tolist(),"utility":float(gain.mean()),"selected_pairs":r["selected_pairs"],"restore":r["restore"],"device":r["device"],"spec":action["spec"]}
    except Exception as e:
        return {"status":STATUS,"observed":False,"action_id":action["action_id"],"state_before":action["state_before"],"segment":action["segment"],"fold":int(seed),"gain":None,"utility":None,"failed":repr(e),"spec":action["spec"]}

def run(cap,out_path,segments=4,workers=8,candidates_per_segment=3):
    d=load_capsule(cap); out=Path(out_path); out.mkdir(parents=True,exist_ok=True); cp=out/"controller_state.json"
    ctrl=StructuralController.load(cp) if cp.exists() else StructuralController(seed=20261005); seen={r["action_id"] for r in ctrl.state["observations"]}; ctx=get_context("spawn")
    with ProcessPoolExecutor(max_workers=int(workers),mp_context=ctx) as pool:
        for seg in range(int(ctrl.state["step"]),int(segments)):
            acts=ctrl.propose(seg,candidates_per_segment); fut=[]
            for ai,a in enumerate(acts):
                for fi,(tr,ho) in enumerate(d["folds"]):
                    od=out/f"segment_{seg:03d}"/a["action_id"][:16]/f"fold_{fi:02d}"; fut.append(pool.submit(_job,(a,d["X"],d["y"],d["parent"],tr,ho,20261005+seg*1000+ai*10+fi,str(od))))
            rows=[f.result() for f in fut]
            for a in acts:
                ar=[r for r in rows if r["action_id"]==a["action_id"]]; good=[r for r in ar if r.get("observed") and r.get("gain") is not None]; g=np.mean([r["gain"] for r in good],axis=0).tolist() if good else None
                ctrl.observe([{**a,"observed":bool(good),"gain":g,"utility":float(np.mean(g)) if g is not None else None,"fold_observations":ar,"failed_folds":len(ar)-len(good),"spec":a["spec"]}],seg); seen.add(a["action_id"])
            ctrl.save(cp); (out/f"segment_{seg:03d}.json").write_text(json.dumps({"status":STATUS,"segment":seg,"controller_state":ctrl.state_hash(),"actions":acts,"all_observations":rows,"unknown_outcomes":[],"query_targets_loaded":False,"outer_targets_loaded":False},indent=2,ensure_ascii=False),encoding="utf-8")
    result={"status":STATUS,"science_status":"RESEARCH_ONLY_NO_OUTER_SCORE","controller_state":ctrl.state_hash(),"observations":len(ctrl.state["observations"]),"query_targets_loaded":False,"outer_targets_loaded":False,"capsule_sha256":d["sha256"],"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}; (out/"RESULT.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8"); return result

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--cap"); ap.add_argument("--out"); ap.add_argument("--segments",type=int,default=4); ap.add_argument("--workers",type=int,default=8); ap.add_argument("--candidates-per-segment",type=int,default=3); ap.add_argument("--audit",action="store_true"); a=ap.parse_args(); d=load_capsule(a.cap)
    if a.audit: print(json.dumps({"status":STATUS,"capsule_sha256":d["sha256"],"X_fit_shape":list(d["X"].shape),"y_fit_shape":list(d["y"].shape),"fold_sizes":[[len(t),len(h)] for t,h in d["folds"]],"query_targets_loaded":False,"outer_targets_loaded":False},ensure_ascii=False)); return
    print(json.dumps(run(a.cap,a.out,a.segments,a.workers,a.candidates_per_segment),ensure_ascii=False))
if __name__=="__main__": main()
