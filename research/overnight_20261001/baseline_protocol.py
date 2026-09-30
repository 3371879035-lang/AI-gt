"""Hash-bound fold-local T2/W07b references for the 2026-10-01 research session.

No full-training fitted weight is used to evaluate held-out training rows. The
seven-network T2 lineage uses declared historical epochs. The 13 new W07b members
choose epochs only inside each fit subset; W07b level calibration is rebuilt from
that subset's own three-fold OOF. Official receipts are never inputs to fitting.
"""
from __future__ import annotations
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OLD = REPO / "research/overnight_20260930"
DATA = OLD / "data"
CACHE = HERE / "cache"
FIVE = REPO / "research/five_candidates_20260930"
T2_KIND = "canonical_fixed_T2_seven_network_v1"
W07_KIND = "W07b_19_unique_members_fold_internal_calibration_v1"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text("utf-8"))


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+f".{os.getpid()}.partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    os.replace(tmp, path)


def module(name, path):
    path = Path(path).resolve()
    if name in sys.modules:
        if Path(sys.modules[name].__file__).resolve() != path:
            raise RuntimeError("Conflicting source origin; use an isolated process")
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec); sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj


def canonical():
    return module("_night1001_canonical", OLD/"canonical_parent.py")


def load_dataset(data_dir=DATA):
    data_dir = Path(data_dir)
    p = read(data_dir/"protocol.json")
    if sha(data_dir/"dataset.npz") != p["dataset_sha256"]:
        raise ValueError("Dataset checksum mismatch")
    with np.load(data_dir/"dataset.npz", allow_pickle=False) as a:
        x, y, ids, names = (a[k].copy() for k in ("X", "y", "ids", "names"))
    if x.shape != (2754,22) or y.shape != (2754,2) or names.tolist() != p["feature_names"] or len(set(ids.tolist())) != 2754:
        raise ValueError("Only canonical 2754-row official training data are allowed")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or (y<=0).any():
        raise ValueError("Invalid training data")
    return x, y, ids, names, p


def get_split(protocol, fold, allow_confirmation=False):
    s = protocol["splits"][fold]
    if s["role"] == "confirmation" and not allow_confirmation:
        raise PermissionError("Historically used confirmation requires frozen finalists")
    tr, va = np.asarray(s["train"],np.int64), np.asarray(s["valid"],np.int64)
    check_indices(tr,va,protocol["rows"])
    return tr,va


def check_indices(tr,va,n):
    for a in (np.asarray(tr),np.asarray(va)):
        if a.ndim!=1 or not len(a) or len(set(a.tolist()))!=len(a) or (a<0).any() or (a>=n).any():
            raise ValueError("Invalid row indices")
    if np.intersect1d(tr,va).size:
        raise ValueError("Fit/query rows overlap")


def w07_recipe():
    frozen=read(FIVE/"FROZEN_SELECTION.json")
    c=next(v for v in frozen["candidates"] if v["kind"]=="w07b")
    # Read only explicit recipe/member fields; do not follow historical path
    # strings, use cached predictions, or import its full-data calibration.
    members=[{k:m[k] for k in ("index","tag","seed","rebuilt_job") if k in m} for m in c["members"]]
    jobs={j["id"]:{k:j[k] for k in ("id","recipe","seed","module")} for j in frozen["jobs"] if j["id"].startswith("pool_")}
    if len(members)!=19 or len({(m["tag"],m["seed"]) for m in members})!=19:
        raise ValueError("W07b requires 19 unique members")
    roles=c["roles"]
    if len(roles["base6"])!=7 or len(roles["top16"])!=16 or any(i<0 or i>=19 for indexes in roles.values() for i in indexes):
        raise ValueError("W07b role membership changed")
    if len(jobs)!=13 or any(j["module"]!="distribution.py" for j in jobs.values()):
        raise ValueError("Unexpected W07b rebuilt member source")
    expected=read(FIVE/"SOURCE_ORIGINS.json")["distribution.py"]["export_source_sha256"]
    if sha(FIVE/"source/distribution.py")!=expected:
        raise ValueError("W07b source checksum mismatch")
    return {"kind":W07_KIND,"members":members,"roles":roles,"jobs":jobs,"source_sha256":expected,
            "formula":".5*(.7*actual_T2_baseline+.3*mean(7 base-role members))+.5*mean(16 top-role members)",
            "calibration":"subtract mean(raw_W07b_OOF - canonical_T2_OOF) inside the current fit subset only",
            "historical_hyperparameter_selection":True,"full_training_calibration_reused":False}


def source_contract(kind="t2"):
    cp=canonical(); _,manifest=cp.source_contract()
    contract={"canonical_recipe_hash":cp.recipe_hash(T2_KIND,{}),"canonical_source_hashes":manifest,
              "canonical_wrapper_sha256":sha(OLD/"canonical_parent.py"),"legacy_bundle_engine_sha256":sha(OLD/"legacy_parent_protocol.py"),
              "baseline_interface_sha256":sha(__file__),"data_sha256":sha(DATA/"dataset.npz"),"protocol_sha256":sha(DATA/"protocol.json")}
    if kind in ("w07b",W07_KIND):contract["w07_recipe"]=w07_recipe()
    elif kind not in ("t2",T2_KIND):raise ValueError("Unknown parent kind")
    return contract


def recipe_hash(kind="t2"):
    contract=source_contract(kind)
    return contract["canonical_recipe_hash"] if kind in ("t2",T2_KIND) else fingerprint(contract)


def _safe_old_bundle(fold,allow_confirmation=False):
    cp=canonical()
    b=cp.get_parent_bundle(fold,build=False,data_dir=DATA,allow_confirmation=allow_confirmation)
    m=b["metadata"]; p=DATA/"parents"/T2_KIND/fold/m["identity"][:20]
    tr,va=get_split(load_dataset()[-1],fold,allow_confirmation)
    if not np.array_equal(b["train_idx"],tr) or not np.array_equal(b["valid_idx"],va):raise ValueError("Historical parent rows differ")
    if m["parent_recipe_hash"]!=recipe_hash("t2") or m["contract"]["dataset_sha256"]!=sha(DATA/"dataset.npz"):
        raise ValueError("Historical parent recipe/data mismatch")
    for trace in m["fit_trace"]:
        fit,ev=set(trace["fit_idx"]),set(trace["eval_idx"])
        if fit&ev or fit&set(va):raise ValueError("Historical parent fit isolation invalid")
        if trace["stage"].startswith("selection") and not fit<=set(b["selection_train_idx"]):raise ValueError("Selection teacher leaked B")
        if not trace["detail"].get("canonical_seven_network_lineage") or not trace["detail"].get("fit_labels_only"):
            raise ValueError("Incomplete canonical fit lineage")
    b.update(path=str(p/"predictions.npz"),prediction_path=str(p/"predictions.npz"),metadata_path=str(p/"metadata.json"),
             interface_contract=source_contract("t2"),historically_reused=True)
    return b


def _canonical_fit(tr,va,build=False):
    """Return local fit directory. New fits write only the 1001 cache directory."""
    cp=canonical(); p=load_dataset()[-1]
    tr,va=np.asarray(tr,np.int64),np.asarray(va,np.int64);check_indices(tr,va,p["rows"])
    identity=cp.fingerprint({"fit":tr.tolist(),"query":va.tolist(),"dataset":p["dataset_sha256"],"recipe":cp.recipe_hash(T2_KIND,p)})
    for root in (DATA,CACHE/"canonical_data"):
        directory=root/"canonical_fits"/identity[:24]
        if (directory/"FIT.json").exists():
            meta=read(directory/"FIT.json")
            if meta["identity"]!=identity or sha(directory/"prediction.npy")!=meta["prediction_sha256"] or sha(directory/"models/ARTIFACT_MANIFEST.json")!=meta["models_manifest_sha256"]:
                raise ValueError("Local canonical fit checksum mismatch")
            return directory,meta
    if not build:raise FileNotFoundError("Canonical fold-local model missing: "+identity[:24])
    # The legacy engine expects input files next to its output cache. Redirect its
    # reader in this isolated process rather than copying or editing old data.
    original_reader=cp.base.load_dataset
    cp.base.load_dataset=lambda _unused: load_dataset()
    try:
        cp.build_parent(tr,va,kind=T2_KIND,data_dir=CACHE/"canonical_data",return_metadata=True)
    finally:
        cp.base.load_dataset=original_reader
    return _canonical_fit(tr,va,build=False)


def _t2_parts(tr,va,build=False):
    directory,meta=_canonical_fit(tr,va,build)
    cp=canonical(); source,_=cp.source_contract()
    # runtime imports core by its historical name; reject a different already
    # imported core rather than silently reading incompatible serialized models.
    if "core" in sys.modules and Path(sys.modules["core"].__file__).resolve()!=(source/"source/work/v20y_final_20260926/core.py").resolve():
        raise RuntimeError("Canonical T2 requires an isolated source-origin process")
    runtime=module("_night1001_t2_runtime",source/"runtime.py")
    import pandas as pd
    x,_,ids,names,_=load_dataset()
    query=pd.DataFrame(x[va],columns=names.tolist());query.insert(0,"sample_id",ids[va])
    pred,parts=runtime.predict_frame(query,models=directory/"models",return_parts=True)
    frozen=np.load(directory/"prediction.npy",allow_pickle=False)
    if not np.allclose(pred,frozen,rtol=0,atol=1e-8):raise ValueError("Saved local model replay differs")
    return pred,parts,meta


def _member_predict(job,tr,va,build=False):
    import torch
    x,y,_,names,p=load_dataset();recipe=w07_recipe()
    ident=fingerprint({"job":job,"fit_indices":np.asarray(tr).tolist(),"data":p["dataset_sha256"],"source":recipe["source_sha256"]})
    directory=CACHE/"w07_members"/ident[:24];mp,cp=directory/"MODEL.json",directory/"weights.pt"
    d=module("_night1001_w07_distribution",FIVE/"source/distribution.py")
    if mp.exists():
        meta=read(mp)
        if meta["identity"]!=ident or sha(cp)!=meta["weights_sha256"]:raise ValueError("Member model cache mismatch")
        checkpoint=torch.load(cp,map_location="cpu",weights_only=True)
    else:
        if not build:raise FileNotFoundError("Fold-local W07 member not fitted")
        directory.mkdir(parents=True,exist_ok=True);lock=directory/"FITTING.lock"
        handle=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(handle)
        try:
            _,detail=d.fit_predict(job["recipe"],x[tr],y[tr],x[tr][:4],seed=job["seed"],feature_names=names.tolist())
            checkpoint=d.EXPORTED_CHECKPOINT;torch.save(checkpoint,cp)
            meta={"identity":ident,"fit_idx":np.asarray(tr).tolist(),"job":job,"source_sha256":recipe["source_sha256"],"weights_sha256":sha(cp),
                  "epochs":int(detail["selected_epochs"]),"epoch_selection":"current fit subset internal selection only", "evaluation_labels_used":False,
                  "inner_train_global_idx":np.asarray(tr)[detail["inner_train_indices"]].tolist(),"inner_stop_global_idx":np.asarray(tr)[detail["inner_stop_indices"]].tolist(),
                  "runtime_seconds":detail["runtime_seconds"]}
            save(mp,meta)
        finally:lock.unlink(missing_ok=True)
    config=d.validate_recipe(checkpoint["recipe"]);columns=config["input_features"]
    net=d._model(len(columns),np.ones((2,2)),checkpoint["cols"],config,checkpoint["seed"])
    net.load_state_dict(checkpoint["state_dict"]);net.eval()
    arr=x[va][:,[names.tolist().index(n) for n in columns]]
    arr=(arr-np.asarray(checkpoint["center"]))/np.asarray(checkpoint["scale"])
    with torch.no_grad():
        out=np.concatenate([net(torch.tensor(arr[i:i+config["batch_size"]],dtype=torch.float32)).numpy() for i in range(0,len(arr),config["batch_size"])])
    return (out[:,0,1] if out.ndim==3 else out[:,0]),meta


def raw_w07_predict(tr,va,build=False):
    p=load_dataset()[-1];tr,va=np.asarray(tr,np.int64),np.asarray(va,np.int64);check_indices(tr,va,p["rows"])
    parent,parts,cm=_t2_parts(tr,va,build)
    recipe=w07_recipe();six=[260927,260928,260931,260932,260933,260934];members=[];trace=[]
    for m in recipe["members"]:
        if "rebuilt_job" in m:
            pred,meta=_member_predict(recipe["jobs"][m["rebuilt_job"]],tr,va,build);trace.append(meta)
        else:pred=parts["expert_times"][six.index(m["seed"])]
        members.append(pred)
    matrix=np.asarray(members,float);roles=recipe["roles"]
    raw=.5*(.7*parts["actual_baseline_time"]+.3*matrix[roles["base6"]].mean(0))+.5*matrix[roles["top16"]].mean(0)
    return np.column_stack((parent[:,0],raw)),parent,{"canonical_fit":cm,"members":trace,"member_count":19}


def crossfit(rows,protocol,predictor,stage):
    from sklearn.model_selection import KFold
    rows=np.asarray(rows,np.int64);out=np.full((len(rows),2),np.nan);coverage=np.zeros(len(rows),int);trace=[]
    for i,(a,b) in enumerate(KFold(protocol["parent_oof_splits"],shuffle=True,random_state=protocol["parent_oof_seed"]).split(rows)):
        prediction,meta=predictor(rows[a],rows[b]);out[b]=prediction;coverage[b]+=1
        trace.append({"stage":f"{stage}/inner{i}","fit_idx":rows[a].tolist(),"eval_idx":rows[b].tolist(),"detail":meta})
    if not np.all(coverage==1) or not np.isfinite(out).all():raise ValueError("Incomplete OOF coverage")
    return out,trace


def calibrated_w07_predict(tr,va,build=False):
    """Every requested W07 prediction obtains its own fit-only calibration."""
    protocol=load_dataset()[-1];tr,va=np.asarray(tr,np.int64),np.asarray(va,np.int64);check_indices(tr,va,protocol["rows"])
    identity=fingerprint({"kind":W07_KIND,"recipe":recipe_hash("w07b"),"data":protocol["dataset_sha256"],"train":tr.tolist(),"query":va.tolist(),"calibration_oof_seed":protocol["parent_oof_seed"]})
    directory=CACHE/"w07_predictions"/identity[:24];report=directory/"PREDICTION.json";arrays=directory/"prediction.npz"
    if report.exists():
        meta=read(report)
        if meta["identity"]!=identity or sha(arrays)!=meta["prediction_sha256"]:raise ValueError("Calibrated cache identity mismatch")
        with np.load(arrays,allow_pickle=False) as a:return a["pred"].copy(),meta
    if not build:raise FileNotFoundError("W07 calibrated parent is not prepared")
    deltas=[]
    def fit_cal(a,b):
        raw,parent,detail=raw_w07_predict(a,b,build=True)
        deltas.extend((raw[:,1]-parent[:,1]).tolist())
        return raw,detail
    oof,trace=crossfit(tr,protocol,fit_cal,"calibration")
    shift=float(np.mean(deltas))
    raw,parent,detail=raw_w07_predict(tr,va,build=True)
    pred=raw.copy();pred[:,1]-=shift
    if not np.isfinite(pred).all() or (pred<=0).any():raise ValueError("Invalid calibrated prediction")
    directory.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(arrays,pred=pred,raw=raw,t2=parent,train_idx=tr,valid_idx=va,train_raw_oof=oof)
    meta={"identity":identity,"kind":W07_KIND,"parent_recipe_hash":recipe_hash("w07b"),"prediction_sha256":sha(arrays),"calibration_shift_minutes":shift,
          "calibration_fit_idx":tr.tolist(),"calibration_trace":trace,"outer_fit":detail,"historically_reused":True,"official_score":None,"full_data_calibration_used":False}
    save(report,meta)
    return pred,meta


def nested_bundle(tr,va,protocol,predictor):
    from sklearn.model_selection import train_test_split
    a,b=train_test_split(tr,test_size=protocol["selection_fraction"],random_state=protocol["selection_seed"])
    pa,ta=crossfit(a,protocol,predictor,"selection_train_oof")
    pb,mb=predictor(a,b);pt,tt=crossfit(tr,protocol,predictor,"outer_train_oof");pv,mv=predictor(tr,va)
    return {"train_idx":tr,"valid_idx":va,"selection_train_idx":a,"selection_valid_idx":b,
            "selection_train_oof":pa,"selection_valid_pred":pb,"train_oof":pt,"valid_pred":pv}, ta+[{"stage":"selection_valid","fit_idx":a.tolist(),"eval_idx":b.tolist(),"detail":mb}]+tt+[{"stage":"outer_valid","fit_idx":tr.tolist(),"eval_idx":va.tolist(),"detail":mv}]


def get_outer_parent(fold,kind="t2",build=False,allow_confirmation=False):
    tr,va=get_split(load_dataset()[-1],fold,allow_confirmation)
    if kind in ("t2",T2_KIND):
        b=get_parent_bundle(fold,"t2",build,allow_confirmation)
        return {"train_idx":tr,"valid_idx":va,"valid_pred":b["valid_pred"],"metadata":b["metadata"],
                "path":b["prediction_path"],"prediction_path":b["prediction_path"],"metadata_path":b["metadata_path"]}
    if kind not in ("w07b",W07_KIND):raise ValueError("Unknown parent kind")
    pred,meta=calibrated_w07_predict(tr,va,build)
    return {"train_idx":tr,"valid_idx":va,"valid_pred":pred,"metadata":meta}


def get_parent_bundle(fold,kind="t2",build=False,allow_confirmation=False):
    protocol=load_dataset()[-1];tr,va=get_split(protocol,fold,allow_confirmation)
    if kind in ("t2",T2_KIND):
        try:return _safe_old_bundle(fold,allow_confirmation)
        except FileNotFoundError:
            if not build:raise
        def predictor(a,b):
            directory,meta=_canonical_fit(a,b,build=True)
            return np.load(directory/"prediction.npy",allow_pickle=False),meta
        parent_kind=T2_KIND
    elif kind in ("w07b",W07_KIND):
        predictor=lambda a,b:calibrated_w07_predict(a,b,build=True)
        parent_kind=W07_KIND
    else:raise ValueError("Unknown parent kind")
    identity=fingerprint({"kind":parent_kind,"fold":fold,"recipe":recipe_hash(kind),"protocol":sha(DATA/"protocol.json"),"interface":sha(__file__)})
    directory=CACHE/"parents"/parent_kind/fold/identity[:20];npz=directory/"predictions.npz";meta_path=directory/"metadata.json"
    if meta_path.exists():
        meta=read(meta_path)
        if meta["identity"]!=identity or sha(npz)!=meta["prediction_sha256"]:raise ValueError("Parent bundle corrupted")
        with np.load(npz,allow_pickle=False) as a:bundle={k:a[k].copy() for k in a.files}
    else:
        if not build:raise FileNotFoundError("Nested parent bundle has not been prepared")
        directory.mkdir(parents=True,exist_ok=True);lock=directory/"BUILDING.lock"
        fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
        try:
            bundle,trace=nested_bundle(tr,va,protocol,predictor)
            np.savez_compressed(npz,**bundle)
            meta={"identity":identity,"kind":parent_kind,"parent_recipe_hash":recipe_hash(kind),"prediction_sha256":sha(npz),"fit_trace":trace,"fit_count":8,
                  "contract":{"protocol_sha256":sha(DATA/"protocol.json"),"dataset_sha256":protocol["dataset_sha256"],"train_idx":tr.tolist(),"valid_idx":va.tolist()},
                  "source_contract":source_contract(kind),"historically_reused":True,"official_score":None,"full_training_weights_used":False}
            save(meta_path,meta)
        finally:lock.unlink(missing_ok=True)
    bundle.update(metadata=meta,path=str(npz),prediction_path=str(npz),metadata_path=str(meta_path),historically_reused=True)
    return bundle


if __name__=="__main__":
    import argparse
    a=argparse.ArgumentParser();a.add_argument("--fold",default="dev0");a.add_argument("--kind",choices=["t2","w07b"],default="t2");a.add_argument("--build",action="store_true");a.add_argument("--outer-only",action="store_true")
    args=a.parse_args();fn=get_outer_parent if args.outer_only else get_parent_bundle
    b=fn(args.fold,kind=args.kind,build=args.build)
    print(json.dumps({"fold":args.fold,"kind":args.kind,"rows":len(b["valid_idx"]),"identity":b["metadata"]["identity"]},ensure_ascii=False))
