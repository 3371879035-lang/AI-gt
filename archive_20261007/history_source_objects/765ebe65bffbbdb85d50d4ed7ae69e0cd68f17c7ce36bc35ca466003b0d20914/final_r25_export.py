from __future__ import annotations
"""Full-data export audit for R25 RG12+ratio32 candidate.

Fits only on official train rows and targets. Test rows are feature-only inference.
No official labels, leaderboard values, RL, upload, or D:\\AI+钢铁1 access.
"""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
from pathlib import Path
import json, hashlib, shutil, zipfile, subprocess, csv, sys, time
import importlib.util
import numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(r"D:\\AI+钢铁")
DATA=ROOT/r"repro_repo/work/v20y_final_20260926/data"
RESEARCH=ROOT/r"research/overnight_20260929"
KIT=RESEARCH/r"final_r25_kit"
OUTZIP=ROOT/r"求放过_R25_RG12Ratio32_322_submission.zip"
OUTJSON=RESEARCH/r"FINAL_CANDIDATE_AUDIT.json"
FULL=RESEARCH/r"final_r25_full"
if KIT.exists(): shutil.rmtree(KIT)
if FULL.exists(): shutil.rmtree(FULL)
(KIT/r"model/experts").mkdir(parents=True)
(KIT/r"code").mkdir(parents=True)
(FULL).mkdir(parents=True)
# Load the same frozen data reader used by the research scripts.
sys.path.insert(0,str(ROOT/r"repro_repo/work/v20y_final_20260926"))
import core
frames=core.read_train(DATA)
test=core.read_test(DATA)
NAMES=list(core.ALL_FEATURES)
X=frames[NAMES].to_numpy(float); Y=frames[["tap_iron","tap_time_len"]].to_numpy(float); XE=test[NAMES].to_numpy(float)
assert X.shape[0] > 0 and XE.shape[0] == 322
# Load distributions without running their module main blocks.
def load_module(name,path):
    sp=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
D_RG=load_module("distribution_residual_gate_full",RESEARCH/r"distribution_residual_gate.py")
D_RAT=load_module("distribution_min_epoch_full",RESEARCH/r"distribution_min_epoch.py")
# Build recipes exactly as the confirmed fold-local experiments.
base_recipe=json.loads((ROOT/r"repro_repo/work/structural_dream_20260927_r03_submission/CANDIDATES.json").read_text(encoding="utf-8"))[0]["recipe"]
P0=json.loads(json.dumps(base_recipe["pair_names"]))
def rg_cfg():
    r=json.loads(json.dumps(base_recipe)); r.update(target_scope="time",mode="median_mae",width=12,depth=2,backbone="additive",pair_names=P0,interaction_kind="residual_gate",min_epochs=max(80,int(r.get("min_epochs",80))),epochs=max(240,int(r.get("epochs",240))))
    return r
def rat_cfg():
    r=json.loads(json.dumps(base_recipe)); r.update(target_scope="time",mode="median_mae",width=32,depth=2,backbone="additive",pair_names=P0,interaction_kind="product_augmented",min_epochs=max(80,int(r.get("min_epochs",80))),epochs=max(240,int(r.get("epochs",240))))
    return r
# Parent MDV2 and six frozen T2 full-test experts.
with np.load(ROOT/r"T2_repro_kit/baseline/mdv2_time.npz",allow_pickle=False) as z: mdv2=np.asarray(z["base_time"],float).copy()
assert mdv2.shape == (322,)
BASE=(260927,260928,260931,260932,260933,260934)
base_preds=[]
for s in BASE:
    with np.load(ROOT/r"T2_repro_kit/experts"/f"pred_{s}.npz",allow_pickle=False) as z:
        arr=np.asarray(z["pred"],float).copy()
    assert arr.shape==(322,2) and np.isfinite(arr).all() and (arr>0).all()
    base_preds.append(arr)
# Full-train Anchor for the ratio branch. Anchor uses only training data/labels.
started=time.time()
with threadpool_limits(limits=1):
    anchor_model=core.Anchor(historical=False).fit(frames)
    anchor_train=np.asarray(anchor_model.predict(frames)[:,1],float)
    anchor_test=np.asarray(anchor_model.predict(test)[:,1],float)
assert np.isfinite(anchor_train).all() and np.isfinite(anchor_test).all() and (anchor_train>0).all() and (anchor_test>0).all()
np.savez_compressed(FULL/"full_anchor.npz",train=anchor_train,test=anchor_test)
anchor_meta={"fit_rows":int(len(frames)),"test_rows":int(len(test)),"historical":False,"train_sha256":hashlib.sha256(np.ascontiguousarray(anchor_train).tobytes()).hexdigest(),"test_sha256":hashlib.sha256(np.ascontiguousarray(anchor_test).tobytes()).hexdigest(),"runtime_seconds":time.time()-started,"labels_used":"training targets only","test_labels_used":False}
(FULL/"full_anchor.json").write_text(json.dumps(anchor_meta,ensure_ascii=False,indent=2),encoding="utf-8")
# Strip ndarray-heavy metadata while retaining selector, hashes, and representative curves.
def clean(v):
    if isinstance(v,np.ndarray): return None
    if isinstance(v,dict): return {str(k):clean(x) for k,x in v.items() if not isinstance(x,np.ndarray)}
    if isinstance(v,(list,tuple)): return [clean(x) for x in v]
    if isinstance(v,(np.integer,)): return int(v)
    if isinstance(v,(np.floating,)): return float(v)
    if isinstance(v,(np.bool_,)): return bool(v)
    return v

def fit_full(label,D,recipe,seed,ytrain):
    t=time.time()
    with threadpool_limits(limits=1):
        pred,meta=D.fit_predict(recipe,X,ytrain,XE,seed=seed,feature_names=NAMES)
    pred=np.asarray(pred,float)
    assert pred.shape==(322,2) and np.isfinite(pred).all() and (pred>0).all()
    payload={"label":label,"seed":seed,"selected_epochs":int(meta.get("selected_epochs",-1)),"actual_epochs":int(meta.get("actual_epochs",-1)),"minimum_epochs":int(meta.get("minimum_inner_training_epochs",recipe.get("min_epochs",-1))),"fitted_state_sha256":meta.get("fitted_state_sha256"),"training_data_sha256":meta.get("training_data_sha256"),"inner_indices_sha256":meta.get("inner_indices_sha256"),"trainable_parameters":meta.get("trainable_parameters"),"backbone_parameters":meta.get("backbone_parameters"),"runtime_seconds":time.time()-t,"evaluation_labels_used":meta.get("evaluation_labels_used"),"evaluation_features_used_for_fitting":meta.get("evaluation_features_used_for_fitting"),"inner":clean(meta.get("inner",{})),"final_curve":clean(meta.get("curve",[])),"recipe":recipe}
    assert payload["selected_epochs"]>=payload["minimum_epochs"]>0
    return pred,payload
# Two full residual-gated experts.
extra=[]; full_records=[]
for seed in (260957,260958):
    pred,meta=fit_full(f"rg12_seed_{seed}",D_RG,rg_cfg(),seed,Y)
    p=FULL/f"rg12_{seed}.npz"; np.savez_compressed(p,pred=pred)
    meta.update({"prediction_path":str(p),"prediction_sha256":hashlib.sha256(p.read_bytes()).hexdigest()})
    (FULL/f"rg12_{seed}.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    extra.append((pred, f"rg12_{seed}")); full_records.append(meta)
# Ratio32 product-augmented full expert. Its target is y_time / full-train Anchor.
yratio=Y.copy(); yratio[:,1]=Y[:,1]/anchor_train
assert np.isfinite(yratio).all() and (yratio[:,1]>0).all()
pred_ratio,meta_ratio=fit_full("ratio32_product_augmented_seed_260960",D_RAT,rat_cfg(),260960,yratio)
ratio=pred_ratio[:,1]
ratio_expert=anchor_test*ratio
assert np.isfinite(ratio_expert).all() and (ratio_expert>0).all()
pred_ratio_export=np.c_[np.full(322,float(np.median(Y[:,0]))),ratio_expert]
p=FULL/"ratio32_260960.npz"; np.savez_compressed(p,pred=pred_ratio_export,ratio=ratio,anchor_test=anchor_test)
meta_ratio.update({"prediction_path":str(p),"prediction_sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"anchor_train_sha256":hashlib.sha256(np.ascontiguousarray(anchor_train).tobytes()).hexdigest(),"anchor_test_sha256":hashlib.sha256(np.ascontiguousarray(anchor_test).tobytes()).hexdigest(),"ratio_target_sha256":hashlib.sha256(np.ascontiguousarray(yratio[:,1]).tobytes()).hexdigest(),"ratio_min":float(ratio.min()),"ratio_max":float(ratio.max()),"ratio_expert_min":float(ratio_expert.min()),"ratio_expert_max":float(ratio_expert.max())})
(FULL/"ratio32_260960.json").write_text(json.dumps(meta_ratio,ensure_ascii=False,indent=2),encoding="utf-8")
full_records.append(meta_ratio)
# Copy frozen parent artifacts into kit and assemble fixed candidate.
model=KIT/r"model"
shutil.copy2(ROOT/r"T2_repro_kit/baseline/mdv2_time.npz",model/r"mdv2_time.npz")
parent_csv=ROOT/r"T2_repro_kit/champion/ProductAugmented_322_result.csv"
shutil.copy2(parent_csv,model/r"champion_iron.csv")
for s in BASE:
    shutil.copy2(ROOT/r"T2_repro_kit/experts"/f"pred_{s}.npz",model/r"experts"/f"base_{s}.npz")
for pred,label in extra:
    shutil.copy2(FULL/(label+".npz"),model/r"experts"/(label+".npz"))
shutil.copy2(FULL/r"ratio32_260960.npz",model/r"experts/ratio32_260960.npz")
members=[{"index":i,"label":f"base_{s}","path":f"experts/base_{s}.npz"} for i,s in enumerate(BASE)]
members += [{"index":6,"label":"rg12_260957","path":"experts/rg12_260957.npz"},{"index":7,"label":"rg12_260958","path":"experts/rg12_260958.npz"},{"index":8,"label":"ratio32_260960","path":"experts/ratio32_260960.npz"}]
for m in members: m["sha256"]=hashlib.sha256((model/m["path"]).read_bytes()).hexdigest()
(model/r"members.json").write_text(json.dumps({"formula":"0.5*MDV2 + 0.5*mean(6 T2 base experts + rg12 residual-gated width12 seeds260957,260958 + ratio32 product_augmented seed260960)","members":members},ensure_ascii=False,indent=2),encoding="utf-8")
# Assembly code preserves parent iron strings and deterministic formatting.
assemble=r'''import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; MODEL=HERE.parent/'model'
def assemble(out=None):
    spec=json.loads((MODEL/'members.json').read_text(encoding='utf-8')); members=spec['members']
    with np.load(MODEL/'mdv2_time.npz',allow_pickle=False) as z: base=np.asarray(z['base_time'],float)
    times=[]
    for m in members:
        with np.load(MODEL/m['path'],allow_pickle=False) as z:
            a=np.asarray(z['pred'],float)
            if a.shape!=(322,2) or not np.isfinite(a).all() or not (a>0).all(): raise ValueError(m['path'])
            times.append(a[:,1])
    t=.5*base+.5*np.mean(times,axis=0)
    if base.shape!=(322,) or not np.isfinite(t).all() or not (t>0).all(): raise ValueError('invalid time')
    with (MODEL/'champion_iron.csv').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    if len(rows)!=322: raise ValueError('parent iron row count')
    p=Path(out) if out else Path.cwd()/'result.csv'
    with p.open('w',newline='',encoding='utf-8') as f:
        f.write('sample_id,pred_tap_iron,pred_tap_time_len\n')
        for row,tt in zip(rows,t): f.write(f"{row['sample_id']},{row['pred_tap_iron']},{tt:.10f}\n")
    return p
if __name__=='__main__':
    p=assemble(sys.argv[1] if len(sys.argv)>1 else None); print('wrote',p); print('sha256',hashlib.sha256(p.read_bytes()).hexdigest())
'''
(KIT/r"code/assemble.py").write_text(assemble,encoding="utf-8")
# Save complete evidence/curves and training source snapshots.
for src in (RESEARCH/r"distribution_residual_gate.py",RESEARCH/r"distribution_min_epoch.py",ROOT/r"repro_repo/work/v20y_final_20260926/core.py"):
    shutil.copy2(src,KIT/r"code"/(src.name))
(KIT/r"evidence").mkdir()
shutil.copy2(FULL/r"full_anchor.json",KIT/r"evidence/full_anchor.json")
for meta in full_records:
    src=FULL/(Path(meta["prediction_path"]).stem+".json"); shutil.copy2(src,KIT/r"evidence"/src.name)
(KIT/r"evidence/FINAL_CANDIDATE_PROPOSAL.json").write_text((RESEARCH/r"FINAL_CANDIDATE_PROPOSAL.json").read_text(encoding="utf-8-sig"),encoding="utf-8")
# Deterministic assembly, then gates.
result=KIT/r"result_check.csv"
subprocess.run([sys.executable,str(KIT/r"code/assemble.py"),str(result)],check=True)
with result.open(encoding='utf-8',newline='') as f: out_rows=list(csv.DictReader(f))
with parent_csv.open(encoding='utf-8-sig',newline='') as f: parent_rows=list(csv.DictReader(f))
assert len(out_rows)==322 and [r['sample_id'] for r in out_rows]==[r['sample_id'] for r in parent_rows]
assert [r['pred_tap_iron'] for r in out_rows]==[r['pred_tap_iron'] for r in parent_rows]
for r in out_rows:
    assert float(r['pred_tap_iron'])>0 and float(r['pred_tap_time_len'])>0 and np.isfinite(float(r['pred_tap_time_len']))
# zip only result.csv
if OUTZIP.exists(): OUTZIP.unlink()
with zipfile.ZipFile(OUTZIP,'w',compression=zipfile.ZIP_DEFLATED) as z: z.write(result,arcname='result.csv')
with zipfile.ZipFile(OUTZIP) as z:
    assert z.namelist()==['result.csv'] and z.read('result.csv')==result.read_bytes()
# Reproducibility rerun from kit code must be byte-identical.
rere=KIT/r"repro_rerun.csv"; subprocess.run([sys.executable,str(KIT/r"code/assemble.py"),str(rere)],check=True)
assert rere.read_bytes()==result.read_bytes()
# Audit details and hashes.
audit={"candidate":"求放过_R25_RG12Ratio32_322_submission","formula":"0.5*MDV2 + 0.5*mean(6 T2 base experts + rg12 residual-gated width12 seeds260957,260958 + ratio32 product_augmented seed260960)","parent":"T2_6seed_ProductTime","train_rows":int(len(frames)),"test_rows":int(len(test)),"result_rows":len(out_rows),"columns":list(out_rows[0]),"result_sha256":hashlib.sha256(result.read_bytes()).hexdigest(),"zip_sha256":hashlib.sha256(OUTZIP.read_bytes()).hexdigest(),"zip_members":zipfile.ZipFile(OUTZIP).namelist(),"reproducible_byte_identical":True,"parent_iron_exact":True,"finite_positive":True,"mdv2_sha256":hashlib.sha256((model/r'mdv2_time.npz').read_bytes()).hexdigest(),"members":members,"full_records":full_records,"anchor":anchor_meta,"data_boundary":{"test_labels_read":False,"official_score_read":False,"rl":False,"upload":False},"paths":{"kit":str(KIT),"result":str(result),"zip":str(OUTZIP)}}
OUTJSON.write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
# copy audit to kit evidence
shutil.copy2(OUTJSON,KIT/r"evidence/FINAL_CANDIDATE_AUDIT.json")
print(json.dumps({"status":"PASS","zip":str(OUTZIP),"zip_sha256":audit["zip_sha256"],"result_sha256":audit["result_sha256"],"rows":len(out_rows),"selected_epochs":[(x['label'],x['selected_epochs']) for x in full_records]},ensure_ascii=False))
