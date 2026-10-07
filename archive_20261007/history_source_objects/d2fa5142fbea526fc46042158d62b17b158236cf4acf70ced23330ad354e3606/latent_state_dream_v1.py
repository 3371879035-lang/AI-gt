from __future__ import annotations

"""Model-led dual-target latent process-state search.

This branch is training-side and intentionally different from the rejected
parent-relative pair residuals.  A finite policy chooses a physical two-view
state representation and a shared/split dual decoder.  All preprocessing and
CCA-like loadings are fit on the worker's training rows only.  Validation/outer
labels stay in the main scorer.  Ten candidate jobs x two torch threads is the
actual 20-thread worker contract.
"""
import hashlib, json, os, random, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import numpy as np
import torch
from torch import nn

BASE = Path(r"D:\AI+钢铁4\research\overnight_cpu_20261005")
DATA = Path(r"D:\AI+钢铁2\research\20261002_until22\data\dataset.npz")
PARENT_BUILDER = BASE / "e235_parent_dream_grpo.py"
OUTROOT = BASE / "latent_state_dream_v1_runs"
SEED = 20261005
WORKERS, THREADS = 10, 2
GROUP, MAX_SEGMENTS, UPDATES = 10, 4, 160

VIEWS = {
    "material_process": ([0,3,5,6,7,16,17,18,19,20], [1,2,4,8,9,10,11,12,13,14,15]),
    "energy_pressure": ([0,3,5,7,12,16,18,19,20], [1,2,4,6,8,9,10,11,13,14,15,17]),
    "early_late": (list(range(0,11)), list(range(11,21))),
}
ARCHES = [{"view": v, "rank": r, "decoder": d, "interaction": i}
          for v in VIEWS for r in (1,2) for d in ("shared","split") for i in ("none","product")]


def sha(p: Path) -> str:
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()

SOURCE_SHA = sha(Path(__file__))
DATA_SHA = sha(DATA)


def wmape(p,y):
    p=np.asarray(p); y=np.asarray(y)
    return np.abs(p-y).sum(0)/np.maximum(np.abs(y).sum(0),1e-12)


def fit_state(train, query, spec):
    train=np.asarray(train,float); query=np.asarray(query,float)
    aidx,bidx=VIEWS[spec["view"]]
    mu=train[:,:21].mean(0); sd=train[:,:21].std(0)+1e-5
    zt=(train[:,:21]-mu)/sd; zq=(query[:,:21]-mu)/sd
    a,b=zt[:,aidx],zt[:,bidx]; aq,bq=zq[:,aidx],zq[:,bidx]
    # Deterministic cross-view singular coordinates, fit-only statistics.
    # Keep the fit-only centering statistics before centering the train view.
    am=a.mean(0,keepdims=True); bm=b.mean(0,keepdims=True)
    a=a-am; b=b-bm
    aq=aq-am; bq=bq-bm
    c=a.T@b/max(len(a)-1,1); u,s,vh=np.linalg.svd(c,full_matrices=False)
    r=int(spec["rank"]); u=u[:,:r]; v=vh.T[:,:r]
    for k in range(r):
        if np.sum((a@u[:,k])>=0) < np.sum((a@u[:,k])<0): u[:,k]*=-1; v[:,k]*=-1
    za,zb=(a@u),(b@v); zqa,zqb=(aq@u),(bq@v)
    # retain standardized raw process view plus explicit agreement/disagreement
    def make(z,za,zb):
        out=[z,za,zb,za-zb]
        if spec["interaction"]=="product": out.append(za*zb)
        cat=z[:,0:0]
        return np.concatenate(out,1).astype(np.float32)
    return make(zt,za,zb),make(zq,zqa,zqb),{"mu":mu.tolist(),"sd":sd.tolist(),"u":u.tolist(),"v":v.tolist(),"s":s[:r].tolist(),"view":spec["view"],"rank":r}


class Net(nn.Module):
    def __init__(self,dim,spec):
        super().__init__(); h=24
        def trunk(): return nn.Sequential(nn.Linear(dim,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU())
        if spec["decoder"]=="shared":
            self.shared=trunk(); self.head=nn.Linear(h,2); self.split=None
        else:
            self.shared=None; self.head=None
            self.split=nn.ModuleList([nn.Sequential(nn.Linear(dim,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU(),nn.Linear(h,1)),nn.Sequential(nn.Linear(dim,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU(),nn.Linear(h,1))])
    def forward(self,x):
        if self.shared is not None:return self.head(self.shared(x))
        return torch.cat([m(x) for m in self.split],1)


def worker(args):
    job,spec,train_x,train_y,query_x,seed,updates = args
    # Inter-op threads are configured once before worker creation; setting
    # them repeatedly inside a worker raises after the first parallel op.
    torch.set_num_threads(THREADS)
    np.random.seed(seed); random.seed(seed); torch.manual_seed(seed)
    a,b,state=fit_state(train_x,query_x,spec)
    model=Net(a.shape[1],spec); opt=torch.optim.AdamW(model.parameters(),lr=0.0015,weight_decay=0.002)
    ta=torch.tensor(a); ty=torch.tensor(np.log(np.maximum(train_y,1e-5)),dtype=torch.float32); tb=torch.tensor(b)
    curve=[]
    for step in range(int(updates)):
        opt.zero_grad(set_to_none=True); raw=model(ta); loss=((raw-ty)**2).mean()+0.01*(raw.mean(0)**2).mean(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),2.0); opt.step()
        if step in (0,updates-1): curve.append({"step":step,"loss":float(loss.detach())})
    with torch.inference_mode(): pred=torch.exp(torch.clamp(model(tb),-2,8)).numpy()
    d=Path(job); d.mkdir(parents=True,exist_ok=True)
    torch.save({"model":model.state_dict(),"optimizer":opt.state_dict(),"torch_rng":torch.get_rng_state(),"numpy_rng":np.random.get_state(),"python_rng":random.getstate(),"spec":spec,"seed":seed,"updates":updates,"state":state,"curve":curve,"source_sha256":SOURCE_SHA},d/"checkpoint.pt")
    np.save(d/"prediction.npy",pred)
    (d/"MANIFEST.json").write_text(json.dumps({"schema":"latent_state_job_v1","job":str(d),"spec":spec,"seed":seed,"updates":updates,"fit_rows":len(train_x),"query_rows":len(query_x),"query_labels_in_worker":False,"prediction_sha256":hashlib.sha256(pred.tobytes()).hexdigest(),"source_sha256":SOURCE_SHA,"data_sha256":DATA_SHA},ensure_ascii=False,indent=2),encoding="utf-8")
    return {"spec":spec,"pred":pred,"fit_curve":curve,"state":state,"job":str(d)}


def load_caps(X,Y,names):
    import importlib.util
    sp=importlib.util.spec_from_file_location("parent_builder",PARENT_BUILDER); m=importlib.util.module_from_spec(sp); sys.modules["parent_builder"]=m; sp.loader.exec_module(m)
    return m.build_parent_capsules(X,Y,names)


def make_inner_indices(idx,dev):
    rng=np.random.default_rng(SEED+dev); ids=np.asarray(idx,int).copy(); rng.shuffle(ids); chunks=np.array_split(ids,3); return [(np.concatenate([chunks[j] for j in range(3) if j!=k]),chunks[k]) for k in range(3)]


def run_fold(dev,X,Y,cap,out):
    # Main owns labels. Workers receive train labels only and query X only.
    outer_train=cap["ti"]; outer_valid=cap["vi"]; inner=make_inner_indices(outer_train,dev)
    logits=torch.zeros(len(ARCHES),requires_grad=True); policy_opt=torch.optim.Adam([logits],lr=.08)
    tried=set(); fails=0; timeline=[]; best=None
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
      for seg in range(MAX_SEGMENTS):
        available=[i for i in range(len(ARCHES)) if i not in tried]
        if len(available)<GROUP: break
        p=torch.softmax(logits.detach()[available],0); gen=torch.Generator().manual_seed(SEED+dev*1000+seg); chosen=torch.multinomial(p,GROUP,replacement=False,generator=gen).tolist(); chosen=[available[i] for i in chosen]
        tried.update(chosen); tasks=[]
        for slot,ai in enumerate(chosen):
          spec=ARCHES[ai]; tasks.append((out/f"dev{dev}"/f"segment_{seg:02d}"/f"arch_{ai:02d}",spec, [X[tr] for tr,va in inner],[Y[tr] for tr,va in inner], [X[va] for tr,va in inner],SEED+dev*10000+seg*100+slot,UPDATES))
        # worker handles a list of inner folds; score stays in main using y_valid.
        outs=list(pool.map(worker_inner,tasks))
        rewards=[]; rows=[]
        for ai,o in zip(chosen,outs):
          gains=[]
          for (tr,va),pred in zip(inner,o["preds"]):
            # Inner selection uses only an absolute held-out metric.  The exact
            # E235 parent is scored only on the sealed outer fold; its in-sample
            # outer-train predictions are never used as an inner teacher.
            gains.append((-wmape(pred,Y[va])).tolist())
          g=np.asarray(gains); mean=g.mean(0); reward=float(np.min(mean)+.25*np.mean(mean)); rows.append({"arch_id":ai,"spec":ARCHES[ai],"inner_scores":g.tolist(),"mean_score":mean.tolist(),"reward":reward,"job":o["jobs"]}); rewards.append(reward)
          if best is None or reward>best["reward"]: best=rows[-1]
        rr=torch.tensor(rewards); adv=(rr-rr.mean())/(rr.std(unbiased=False)+1e-8); lp=torch.log_softmax(logits,0)[torch.tensor(chosen)]; loss=-(lp*adv.detach()).mean()-.003*torch.distributions.Categorical(logits=logits).entropy(); policy_opt.zero_grad(); loss.backward(); policy_opt.step()
        dual=best is not None and np.all(np.asarray(rows[-1]["mean_score"])>-0.04)
        if dual: fails=0;decision="deepen"
        else: fails+=1;decision="branch" if fails<4 else "stop"
        rec={"segment":seg,"chosen":chosen,"trials":rows,"decision":decision,"failed_segments":fails,"policy_loss":float(loss.detach())}; timeline.append(rec); (out/f"dev{dev}"/f"segment_{seg:02d}.json").write_text(json.dumps(rec,ensure_ascii=False,indent=2),encoding="utf-8")
        if decision=="stop":break
    if best is None:return {"dev":dev,"status":"NO_GRAPH","segments":len(timeline)}
    spec=best["spec"]
    # Outer task is sealed after policy choice; outer labels remain in main.
    outer_task=(out/f"dev{dev}"/"outer"/"arch_selected",spec,[X[outer_train]],[Y[outer_train]],[X[outer_valid]],SEED+70000+dev,UPDATES)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool: oo=worker_inner(outer_task)
    pred=oo["preds"][0]; base=wmape(cap["pv"],Y[outer_valid]); cand=wmape(pred,Y[outer_valid]); gain=base-cand
    return {"dev":dev,"status":"COMPLETED","selected":best,"outer_parent_wmape":base.tolist(),"outer_candidate_wmape":cand.tolist(),"outer_gain":gain.tolist(),"both_positive":bool(np.all(gain>1e-5)),"segments":len(timeline),"failed_segments":fails,"e235_parent_maxdiff":cap["maxdiff"]}


def worker_inner(args):
    job,spec,tx,ty,qx,seed,updates=args; preds=[]; jobs=[]; curves=[]
    # Each inner fold is a separate fit within the same worker; query labels never enter.
    for k,(a,y,b) in enumerate(zip(tx,ty,qx)):
        r=worker((Path(job)/f"inner_{k}",spec,a,y,b,seed+k,updates)); preds.append(r["pred"]); jobs.append(r["job"]); curves.append(r["fit_curve"])
    return {"preds":preds,"jobs":jobs,"curves":curves}


def main():
    global SOURCE_SHA,DATA_SHA
    SOURCE_SHA=sha(Path(__file__)); DATA_SHA=sha(DATA); run=OUTROOT/(time.strftime("run_%Y%m%d_%H%M%S")); run.mkdir(parents=True,exist_ok=True)
    z=np.load(DATA,allow_pickle=False); X=z["X"].astype(float); Y=z["y"].astype(float); names=z["names"].tolist(); torch.set_num_threads(1); torch.set_num_interop_threads(1)
    freeze={"schema":"latent_state_dream_freeze_v1","source_sha256":SOURCE_SHA,"data_sha256":DATA_SHA,"workers":WORKERS,"threads_per_worker":THREADS,"effective_threads":WORKERS*THREADS,"grammar_size":len(ARCHES),"group":GROUP,"updates":UPDATES,"official_feedback_used":False,"test_labels_used":False,"external_pretrained_used":False,"candidate_zip_created":False,"worker_query_labels":False}; (run/"FREEZE.json").write_text(json.dumps(freeze,ensure_ascii=False,indent=2),encoding="utf-8")
    caps=load_caps(X,Y,names); (run/"PARENT_CAPSULE.json").write_text(json.dumps({str(k):{"maxdiff":v["maxdiff"],"retrain_maxdiff":v["retrain_maxdiff"]} for k,v in caps.items()},indent=2),encoding="utf-8")
    results=[run_fold(d,X,Y,caps[d],run) for d in range(3)]; passed=all(r.get("both_positive",False) for r in results); out={"schema":"latent_state_dream_result_v1","status":"COMPLETED_DUAL_GATE" if passed else "COMPLETED_RESEARCH_ONLY_NO_GATE","results":results,"all_three_dual_positive":passed,"candidate_zip_created":False,"official_score":None,"source":freeze,"reflection":"Model-led physical two-view state search; all held labels were scored by main only after worker prediction sealing."}; (run/"RESULT.json").write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8"); print(json.dumps({"status":out["status"],"run":str(run),"outer_gain":[r.get("outer_gain") for r in results]},ensure_ascii=False),flush=True)


if __name__=="__main__":
    if "--run" not in sys.argv: raise SystemExit("inert; use --run")
    main()
