import os,glob,json,hashlib,time
from pathlib import Path
Z=Path("Z:/"); B=Z/"research"; OUT=B/"dream_rsi_v7"; OUT.mkdir(parents=True,exist_ok=True)
dirs=("cfgpool","rndpool","xpool","newpool2","newpool4")
def sha(p, n=1<<20):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        while True:
            b=f.read(n)
            if not b: break
            h.update(b)
    return h.hexdigest()
# key set = has both fold arrays and full preds (same rule as the ticket)
keys=[]
for d in dirs:
    pool={}
    for p in sorted(glob.glob(str(B/d/"pool"/"*.npz"))):
        bn=os.path.basename(p)
        if "__" not in bn: continue
        tag,seed=bn.split("__")[0],bn.split("__")[1]
        pool.setdefault((tag,seed),{})[bn.split("__")[2][:-4]]=p
    full={}
    for p in sorted(glob.glob(str(B/d/"pred_")+"*_full.npz")):
        bn=os.path.basename(p)[5:-9]
        parts=bn.split("_"); full[("_".join(parts[:-1]),parts[-1])]=p
    for k,v in pool.items():
        if k in full and len(v)==3: keys.append((d,k[0],k[1],v,full[k]))
print("keys with both fold arrays and full preds: %d"%len(keys),flush=True)
DATA=Z/"repro_repo"/"work/v20y_final_20260926"/"data"
env={"python":"3.14","numpy":"2.4.2","torch":"2.11.0+cpu","scikit-learn":"1.8.0","catboost":"1.2.10","lightgbm":"4.7.0"}
inp={f.name:{"sha256":sha(f),"bytes":f.stat().st_size} for f in DATA.glob("*.csv")}
GENS={"cfgpool":"Z:\\driver\\train_cfg.py (CFG c1..c14/d1..d6/e1..e6/o1)",
      "rndpool":"Z:\\driver\\train_rnd.py (tags r####; per-config cfg_r####.json present)",
      "xpool":"Z:\\driver\\train_x.py (tags x1..x8)",
      "newpool2":"Z:\\driver\\train_seed_pool.py (tag d16)",
      "newpool4":"Z:\\driver\\loop8.py (tags m####)"}
manifest={"created_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
          "scope":"141 full-prediction caches used by RETRAINPOOL_SPOUTv2 (and the pool tickets)",
          "input_files":inp,"library_versions":env,
          "generator_by_family":GENS,
          "provenance_status":"RECONSTRUCTED BY FAMILY, NOT RECORDED AT GENERATION TIME",
          "known_gaps":["exact git/script revision and commit id at generation time",
                        "per-member selected_epochs for full refits (only fold arrays stored 'epochs')",
                        "per-member config diff vs the family default (only rndpool has cfg_r####.json)",
                        "random seeds of the ambient RNG (torch/numpy) beyond the explicit seed argument"],
          "members":[]}
for d,tag,seed,folds,full in keys:
    rec={"family":d,"tag":tag,"seed":seed,"generator":GENS.get(d,"UNKNOWN"),
         "full_pred":full,"full_pred_sha256":sha(full),"full_pred_mtime":int(os.path.getmtime(full)),
         "fold_files":{f:{"path":p,"sha256":sha(p)} for f,p in folds.items()}}
    cfgjson=B/d/("cfg_r%s.json"%tag[1:]) if d=="rndpool" and tag.startswith("r") else None
    if cfgjson and cfgjson.exists(): rec["config_json"]=str(cfgjson); rec["config_json_sha256"]=sha(cfgjson)
    manifest["members"].append(rec)
p=OUT/"PROVENANCE_141.json"; p.write_text(json.dumps(manifest,ensure_ascii=False,indent=1),encoding="utf-8")
from collections import Counter
cnt=Counter(m["family"] for m in manifest["members"])
print("manifest written:",p,p.stat().st_size,"bytes")
print("families:",dict(cnt))
print("members with a config json:",sum(1 for m in manifest["members"] if "config_json" in m))
print("data hashes:",{k:v["sha256"][:12] for k,v in inp.items()})