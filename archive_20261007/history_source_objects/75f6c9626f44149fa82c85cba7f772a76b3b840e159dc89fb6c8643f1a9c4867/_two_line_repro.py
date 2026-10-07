# -*- coding: utf-8 -*-
"""两条线从零复现（官方视角）：A=冻结点参数线；B=全量重训线（铁+181专家+E235暖专家）。
   在全新解压目录、干净 venv、离线 CPU 环境下执行，逐步记录哈希。"""
import json, subprocess, sys, time, hashlib
from pathlib import Path
PY=sys.executable
ROOT=Path(sys.argv[1]).resolve()          # 全新解压出来的作品根目录
DATA=Path(sys.argv[2]).resolve()          # 官方数据目录
OUT=Path(sys.argv[3]).resolve(); OUT.mkdir(parents=True, exist_ok=True)
EXPECT_FINAL="bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28"
EXPECT_E235 ="0208ac203b37fc23c09905620287097567e9c78e555d4c6b0eb13d61c8c4c52c"
R={"root":str(ROOT),"data":str(DATA),"steps":[]}
def log(step,**kw):
    kw["step"]=step; kw["at"]=time.strftime("%H:%M:%S"); R["steps"].append(kw)
    print(json.dumps(kw,ensure_ascii=False),flush=True)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(cmd,timeout=3600):
    t0=time.time()
    r=subprocess.run([str(c) for c in cmd],capture_output=True,text=True,timeout=timeout)
    return r, time.time()-t0

# ---------- 线 A：冻结参数线 ----------
t0=time.time()
r,dt=run([PY,str(ROOT/"AIC-2026-53177580-代码工程/time_pipeline/reproduce_result.py")])
a=ROOT/"reproduced/result.csv"
log("A1_冻结线组装",ok=r.returncode==0,seconds=round(time.time()-t0,2),
    sha256=sha(a)[:64] if a.exists() else None,byte_equal=(sha(a)==EXPECT_FINAL) if a.exists() else False,
    tail=(r.stdout or r.stderr)[-200:])

# ---------- 线 B0：铁模型冷训练 ----------
t0=time.time()
r,dt=run([PY,str(ROOT/"AIC-2026-53177580-代码工程/iron_pipeline/run.py"),"train",
          "--data-dir",str(DATA),"--model-dir",str(OUT/"cold_model")])
log("B1_铁模型冷训练",ok=r.returncode==0,seconds=round(time.time()-t0,1),tail=(r.stdout or r.stderr)[-160:])
t0=time.time()
r,dt=run([PY,str(ROOT/"AIC-2026-53177580-代码工程/iron_pipeline/run.py"),"predict",
          "--data-dir",str(DATA),"--model-dir",str(OUT/"cold_model"),"--out-dir",str(OUT/"cold_iron")])
import csv, numpy as np
frozen=np.array([float(x) for x in (ROOT/"AIC-2026-53177580-模型文件/inputs/e235_iron.txt").read_text(encoding="utf-8").split()])
got=np.array([float(x[1]) for x in list(csv.reader((OUT/"cold_iron/result.csv").open(encoding="utf-8-sig")))[1:]])
log("B2_铁模型冷推理",ok=r.returncode==0,seconds=round(time.time()-t0,1),
    iron_max_abs_diff=float(np.abs(got-frozen).max()),tail=(r.stdout or r.stderr)[-120:])

# ---------- 线 B1：181 专家全量重训 ----------
t0=time.time()
r,dt=run([PY,str(ROOT/"AIC-2026-53177580-代码工程/time_pipeline/重训专家/retrain_all_experts.py"),
          "--data-dir",str(DATA),"--work",str(OUT/"experts"),"--workers","16"],timeout=7200)
rep=json.loads((OUT/"experts/RETRAIN_REPORT.json").read_text(encoding="utf-8")) if (OUT/"experts/RETRAIN_REPORT.json").exists() else {}
log("B3_181专家重训",ok=r.returncode==0,seconds=round(time.time()-t0,1),
    total=rep.get("total"),identical=rep.get("identical"),max_abs=rep.get("max_abs_diff_overall"))

# ---------- 线 B2：E235 暖专家重训 ----------
tr=ROOT/"AIC-2026-53177580-代码工程/e235_warm_expert_train/research"
t0=time.time()
r,dt=run([PY,"-X","utf8","-B",str(tr/"export_requested_e235.py"),"train","--data-dir",str(DATA)],timeout=3600)
log("B4_E235重训",ok=r.returncode==0,seconds=round(time.time()-t0,1),tail=(r.stdout or r.stderr)[-160:])
kit=tr/"user_requested_E235/MODEL_REPRODUCTION"
t0=time.time()
r,dt=run([PY,"-X","utf8","-B",str(kit/"run_requested_e235.py"),"--kit",str(kit),"--data",str(DATA),"--out",str(OUT/"e235_retrained")])
col=OUT/"e235_retrained/result.csv"
log("B5_E235重训后推理",ok=r.returncode==0,seconds=round(time.time()-t0,1),
    e235_csv_sha256=sha(col) if col.exists() else None,byte_equal_e235=(sha(col)==EXPECT_E235) if col.exists() else False)

# ---------- 线 B3：用「全量重训组件」重新组装 ----------
r,dt=run([PY,str(ROOT/"AIC-2026-53177580-代码工程/validate/verify_full_scratch.py"),
          str(ROOT),str(OUT/"cold_iron"),str(OUT/"experts")])
final=(r.stdout or "")
log("B6_重训组件组装",ok=r.returncode==0,byte_equal=("与榜面提交逐字节一致: True" in final),tail=final[-260:])

# ---------- 收尾校验 ----------
r,_=run([PY,str(ROOT/"AIC-2026-53177580-代码工程/validate/validate_submission.py")])
log("C1_结果校验",ok=r.returncode==0,all_true=(r.stdout.count(": True")>=7),tail=(r.stdout or "")[-160:])
r,_=run([PY,"-m","pytest","-q"], )
p=subprocess.run([PY,"-m","pytest","-q"],cwd=str(ROOT/"AIC-2026-53177580-代码工程/iron_pipeline"),capture_output=True,text=True)
log("C2_pytest",ok=p.returncode==0,tail=(p.stdout or "").strip().splitlines()[-1] if p.stdout else "")
R["expect_final_sha256"]=EXPECT_FINAL
R["expect_e235_sha256"]=EXPECT_E235
Path(OUT/"TWO_LINE_REPRO.json").write_text(json.dumps(R,ensure_ascii=False,indent=1),encoding="utf-8")
print("REPORT_WRITTEN",OUT/"TWO_LINE_REPRO.json",flush=True)