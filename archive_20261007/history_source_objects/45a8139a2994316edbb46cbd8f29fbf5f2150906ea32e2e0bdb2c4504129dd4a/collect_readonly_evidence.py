"""Read-only evidence aggregation; never import or execute audited research code."""
from pathlib import Path
import collections, csv, hashlib, io, json, zipfile, datetime
import numpy as np

ROOT = Path(r"D:\AI+钢铁1")
OUT = Path(__file__).parent
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def mapped(s):
    assert s.startswith("Z:\\")
    p=ROOT/s[3:].replace("\\", "/")
    assert p.resolve().is_relative_to(ROOT.resolve())
    return p
def readj(p): return json.loads(p.read_text(encoding="utf-8-sig"))
manifest_path=ROOT/"research/dream_rsi_v7/PROVENANCE_141.json"
manifest=readj(manifest_path)
provpath=ROOT/"research/dream_rsi_v7/PROV_FULL.json"
prov=readj(provpath)
source_names=["prov_full.py","train_cfg.py","train_x.py","distribution_x.py","dream_v7.py","v7_holdout.py","v7_bag_holdout.py","verified_eval.py","build_retrainpool3.py","build_compl.py","fix_pass.py","audit_unc.py","iron_deep.py"]
sources={str(ROOT/"driver"/n):sha(ROOT/"driver"/n) for n in source_names}
folds={}
for f,n in [("dev0","work/agent_dream_20260927_v4/evidence/r19b/dev0/PROTOCOL.json"),("dev1","work/agent_dream_20260927_v4/evidence/r19b/dev1/PROTOCOL.json"),("dev2","work/structural_dream_20260927_r11_logsmooth/runs/dev2/PROTOCOL.json")]:
    folds[f]=readj(ROOT/"repro_repo"/n)["fold"]
members=[]; predictions=[]; foldpred={f:[] for f in folds}; epochs=[]
for m in manifest["members"]:
    p=mapped(m["full_pred"])
    with np.load(p,allow_pickle=False) as z:
        a=z["pred"][:,1].copy()
        epochs.append(int(z["selected_epochs"]))
        keys=list(z.files)
    predictions.append(a)
    fc={}
    for f,v in m["fold_files"].items():
        fp=mapped(v["path"])
        with np.load(fp,allow_pickle=False) as z: foldpred[f].append(z["time"].copy())
        fc[f]=sha(fp)==v["sha256"]
    members.append({"family":m["family"],"tag":m["tag"],"seed":m["seed"],"full_hash_matches":sha(p)==m["full_pred_sha256"],"time_values_sha256":hashlib.sha256(a.tobytes()).hexdigest(),"fold_hash_matches":fc,"npz_keys":keys})
data=ROOT/"repro_repo/work/v20y_final_20260926/data"
with (data/"train_samples.csv").open(encoding="utf-8-sig",newline="") as f: train=list(csv.DictReader(f))
y=np.array([float(r["tap_time_len"]) for r in train])
sp=np.array([int(r["spout_no"]) for r in train])
allres=[]; local=[]
for f,d in folds.items():
    va=np.array(d["valid"]); P=np.stack(foldpred[f]); pool=P.mean(0)
    m6=np.mean([np.load(ROOT/"research/overnight_20260929_new/pool"/("base__%d__%s.npz"%(s,f)),allow_pickle=False)["time"] for s in (260927,260928,260931,260932,260933,260934)],axis=0)
    base=ROOT/"repro_repo"/("work/agent_dream_20260927_v4/evidence/r19b/%s"%f)
    if f=="dev2": base=ROOT/"repro_repo/work/structural_dream_20260927_r11_logsmooth/runs/dev2"
    refpath=base/"champion_development_reference.npz"
    ref=np.load(refpath,allow_pickle=False)["pred"][:,1] if refpath.exists() else np.load(base/"MATCHED.npz",allow_pickle=False)["baseline"][:,1]
    ch=[]
    for s in (260927,260928):
        z=np.load(base/("jobs/champion_expert_%d/prediction.npz"%s),allow_pickle=False)
        ch.append(z["raw"][:,1] if "raw" in z.files else z["pred"][:,1])
    mdv=2*ref-np.mean(ch,axis=0); t2=.5*mdv+.5*m6
    routed=np.where(sp[va]==1,pool,t2)
    local.append({"fold":f,"n_valid":len(va),"old_protocol_train_rows":len(d["train"]),"pool_generator_train_rows":len(y)-len(va),"pool_mae":float(np.abs(pool-y[va]).mean()),"T2_reconstructed_mae":float(np.abs(t2-y[va]).mean()),"routed_mae":float(np.abs(routed-y[va]).mean()),"routing_parent_is_not_E235":True})
    allres.append(P-y[va][None,:])
corr=np.corrcoef(np.concatenate(allres,axis=1))
c=corr[np.triu_indices(len(members),1)]
led=[json.loads(s) for s in (ROOT/"research/dream_rsi_v7/ledger.jsonl").read_text().splitlines() if s.strip()]
good=[r for r in led if r.get("status")=="ok"]
dream=[r for r in good if r["op"].startswith("dream:")]
logs=(ROOT/"research/dream_rsi_v7/PROV_FULL.log").read_text().splitlines()
zipnames=["求放过_bf_tap_predict_round2.zip","求放过_RETRAINPOOL_W75_bf_tap_predict_round2.zip","求放过_RETRAINPOOL_SPOUTv2_bf_tap_predict_round2.zip","求放过_RETRAINPOOL_COMPL_bf_tap_predict_round2.zip"]
packages=[]; arrays={}
for n in zipnames:
    p=ROOT/n
    with zipfile.ZipFile(p) as z:
        ns=z.namelist(); b=z.read("result.csv"); rows=list(csv.reader(io.StringIO(b.decode("utf-8-sig"))))
    arrays[n]=rows
    packages.append({"path":str(p),"sha256":sha(p),"csv_sha256":hashlib.sha256(b).hexdigest(),"members":ns,"rows":len(rows)-1,"unique_ids":len(set(r[0] for r in rows[1:]))})
e235path=Path(r"D:\AI+钢铁\research\deepseek_five_audit_20261002\e235_artifact\independent_1\求放过_bf_tap_predict_round2.zip")
assert sha(e235path)=="010e0e6acd4cf612dd646fa9c77d6196f9af3f22444b02a343c8891a15cd4d7a"
with zipfile.ZipFile(e235path) as z: base=list(csv.reader(io.StringIO(z.read("result.csv").decode("utf-8-sig"))))
for pkg,n in zip(packages,zipnames):
    rows=arrays[n]; a=np.array([[float(x) for x in r[1:]] for r in rows[1:]]); b=np.array([[float(x) for x in r[1:]] for r in base[1:]])
    pkg.update(ids_equal_E235=[r[0] for r in rows]==[r[0] for r in base],iron_strings_equal_E235=[r[1] for r in rows]==[r[1] for r in base],time_changed_count=int(np.sum(a[:,1]!=b[:,1])),time_rms_disagreement_E235=float(np.sqrt(np.mean((a[:,1]-b[:,1])**2))),prediction_disagreement_not_error=True)
summary={"created_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"read_only_audit":True,"new_training_or_saved_inference_calls":0,"original_research_code_executed":False,"scope":"D:\\AI+钢铁1 bounded historical artifact/source review","source_sha256":sources,"provenance_full":{"path":str(provpath),"sha256":sha(provpath),"reported":prov,"independently_retrained":False,"log_record_count":len(logs)-1,"log_true_zero_count":sum(s.endswith("True 0.000e+00") for s in logs),"cached_full_hashes_passed":sum(m["full_hash_matches"] for m in members),"cached_fold_hashes_passed":sum(sum(m["fold_hash_matches"].values()) for m in members),"unique_time_arrays":len(set(m["time_values_sha256"] for m in members)),"family_tag_counts":dict(collections.Counter(m["family"]+":"+m["tag"] for m in members)),"selected_epochs_present":len(epochs),"selected_epochs_range":[min(epochs),max(epochs)],"input_hashes_match":{n:sha(data/n)==v["sha256"] for n,v in manifest["input_files"].items()}},"pool141_residual_correlation_training_OOF_only":{"pairs":len(c),"minimum":float(c.min()),"median":float(np.median(c)),"p01":float(np.quantile(c,.01)),"maximum":float(c.max()),"not_independent_and_train_exposure_differs_from_parent":True},"independent_recomposition_of_reported_local_only_numbers":local,"v7_execution":{"ledger_rows":len(led),"successful_rows":len(good),"dream_rows":len(dream),"dream_reward_range":[min(r["reward"] for r in dream),max(r["reward"] for r in dream)],"best_reward":min(r["reward"] for r in good),"last_14_mae_range":[min(r["mae"] for r in good[-14:]),max(r["mae"] for r in good[-14:])],"last_14_seconds_sum":sum(r["seconds"] for r in good[-14:]),"utility_sign_counterexample":{"candidate_A_three_predictions":[-.1,-.1,-.1],"candidate_B_three_predictions":[.2,.2,.2],"LCB_A":-.1,"LCB_B":.2,"current_argmax_selects":"B worse","required_minimization_selects":"A better"},"all_24_proposal_scores_logged":False},"v7_holdout":readj(ROOT/"research/dream_rsi_v7/holdout.json"),"v7_bagged_holdout":readj(ROOT/"research/dream_rsi_v7/holdout_bagged.json"),"package_integrity_not_score_evidence":packages,"members":members,"source_unchanged_during_audit":all(sha(Path(p))==h for p,h in sources.items())}
OUT.mkdir(parents=True,exist_ok=True)
(OUT/"READONLY_EVIDENCE.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({k:v for k,v in summary.items() if k not in ["members","source_sha256"]},ensure_ascii=False,indent=2))
