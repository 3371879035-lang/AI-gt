import sys, os, glob, json, csv, hashlib, shutil
from pathlib import Path
import numpy as np
Z=Path("Z:/"); KIT=Z/"REPRO_KIT_POOL141"; IN=KIT/"inputs"
# 只取"已被逐位复现验证过"的族：cfgpool(c*/d*/e*/o1) 与 xpool(x*)，且要有 fold 与 full 两套
keys=[]
for d in ("cfgpool","xpool"):
    pool={}
    for p in sorted(glob.glob(str(Z/"research"/d/"pool"/"*.npz"))):
        bn=os.path.basename(p)
        if "__" not in bn: continue
        tag,seed,fold=bn[:-4].split("__")
        pool.setdefault((tag,seed),set()).add(fold)
    for p in sorted(glob.glob(str(Z/"research"/d/"pred_*_full.npz"))):
        bn=os.path.basename(p)[5:-9]; parts=bn.split("_"); tag="_".join(parts[:-1]); seed=parts[-1]
        if pool.get((tag,seed))=={"dev0","dev1","dev2"}: keys.append((d,tag,seed,p))
print("可复现专家数:",len(keys),flush=True)
A=np.stack([np.load(p)["pred"][:,1] for _,_,_,p in keys])
np.savez_compressed(IN/"experts_full_time.npz", pool=A)
json.dump([[d,t,s] for d,t,s,_ in keys], open(IN/"expert_keys.json","w"), indent=1)
ref=r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\result.csv"
rows=list(csv.reader(open(ref,encoding="utf-8-sig")))[1:]
json.dump([r[0] for r in rows], open(IN/"sample_ids.json","w"))
open(IN/"e235_iron.txt","w",encoding="utf-8",newline="").write("\n".join(r[1] for r in rows)+"\n")
# 训练代码与配置一起打包（复现用）
for f in ("train_cfg.py","train_x.py","distribution_x.py"):
    shutil.copy2(Z/"driver"/f, KIT/"code"/f)
shutil.copy2(Path(r"D:\AI+钢铁\参赛团队编号-求放过-复赛-队长姓名\参赛团队编号-代码与数据\code\recipe.json"), KIT/"code"/"recipe.json")
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda: f.read(1<<20), b""): h.update(b)
    return h.hexdigest()
man={}
for p in sorted(list(IN.iterdir())+list((KIT/"code").iterdir())):
    man[str(p.relative_to(KIT))]={"sha256":sha(p),"bytes":p.stat().st_size}
json.dump(man, open(KIT/"MANIFEST.json","w"), indent=1)
print("kit files:", list(man))