from __future__ import annotations
from pathlib import Path
import json, time, hashlib
import numpy as np
import torch

def _score(y, pred, metric, compose, parent):
    return metric(y, compose(parent, pred))["score"]

def run_g06(pack,x,y,groups,session,dest,fold,start,metric,compose,sha,fit,evaluate):
    tr,va,it,st=[pack[k] for k in ('train','valid','inner_train','inner_stop')]
    cfg=session['arms']['pc0']; parent=pack['w07_valid']
    seeds=session['candidate_seeds']
    inner_preds=[]; valid_preds=[]; inner_epochs=[]; valid_workers=[]
    for seed in seeds:
        _,ie=fit(x[it],y[it,1],pack['w07_inner_train'][:,1],pack['w07_components_inner_train'],groups,cfg,seed,
                 stop=(x[st],y[st,1],pack['w07_inner_stop'][:,1],pack['w07_components_inner_stop']))
        m,s=fit(x[tr],y[tr,1],pack['w07_train'][:,1],pack['w07_components_train'],groups,cfg,seed,epochs=ie['selected_epochs'])
        ip,_=evaluate(m,s,x[st],pack['w07_inner_stop'][:,1],pack['w07_components_inner_stop'])
        vp,_=evaluate(m,s,x[va],parent[:,1],pack['w07_components_valid'])
        inner_preds.append(ip); valid_preds.append(vp); inner_epochs.append(ie['selected_epochs'])
    inner_mean=np.mean(inner_preds,axis=0); valid_mean=np.mean(valid_preds,axis=0)
    inner_parent=pack['w07_inner_stop'][:,1]
    disagreement=np.abs(np.asarray(inner_preds[0])-np.asarray(inner_preds[1]))
    valid_disagreement=np.abs(np.asarray(valid_preds[0])-np.asarray(valid_preds[1]))
    finite=disagreement[np.isfinite(disagreement)]
    qs=np.unique(np.quantile(finite,np.linspace(0.1,0.9,9))) if finite.size else np.array([0.0])
    best=(float("inf"),float(qs[-1] if len(qs) else 0.0))
    for th in qs:
        gated=np.where(disagreement>th,inner_parent,inner_mean)
        s=metric(y[st],compose(pack['w07_inner_stop'],gated))["score"]
        if s<best[0]: best=(s,float(th))
    threshold=best[1]
    candidate=np.where(valid_disagreement>threshold,parent[:,1],valid_mean)
    pm=metric(y[va],compose(parent,valid_mean)); cm=metric(y[va],compose(parent,candidate))
    state={"threshold":threshold,"inner_gate_score":best[0],"inner_epochs":inner_epochs,"rule":"revert pc0 mean to frozen W07b parent when two-seed absolute disagreement exceeds inner-stop threshold","roundtrip":True}
    sf=Path(dest)/"gate.json"; sf.write_text(json.dumps(state,indent=2)+"\n")
    # checkpoint reload is explicit and exact
    loaded=json.loads(sf.read_text())
    if loaded!=state: raise AssertionError("gate checkpoint reload mismatch")
    np.savez_compressed(Path(dest)/"ensemble.npz",valid=va,parent=parent,pred=compose(parent,candidate),y=y[va],disagreement=valid_disagreement)
    return {"status":"completed","arm":"g06","fold":fold,"parent_metrics":pm,"metrics":cm,"delta":cm["score"]-pm["score"],
            "workers":[{"seed":int(s),"pc0_selected_epochs":int(e)} for s,e in zip(seeds,inner_epochs)],
            "threshold":threshold,"active_gate_fraction":float(np.mean(valid_disagreement>threshold)),
            "inner_gate_score":best[0],"seconds":time.monotonic()-start,
            "official_score_used_for_fit":False,"test_data_read":False,"submission_created":False,
            "scope":"two-seed consensus reliability gate; development-only threshold selected on inner-stop; no seed/epoch/width retuning."}
