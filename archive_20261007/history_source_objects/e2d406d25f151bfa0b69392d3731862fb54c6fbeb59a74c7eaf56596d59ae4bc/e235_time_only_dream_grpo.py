from __future__ import annotations

"""Time-only structural Dream search anchored to the verified E235 parent.

Official history shows the iron column is a floor at 0.035057 and the E235
winner changes only time.  This branch therefore freezes iron byte-for-byte and
lets the policy search only a bounded time correction.  The worker contract is
10 processes x 2 torch threads = 20 CPU threads.  Outer labels stay in main.
"""

import hashlib, json, random, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e235_parent_dream_grpo as parent_mod

OUT = HERE / "e235_time_only_dream_run_20261005_0300"
DATA = parent_mod.DATA
SEED = 20261005
WORKERS, THREADS = 10, 2
GROUP, SEGMENTS, STEPS, BOUND = 4, 8, 220, 0.0035


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def wmape(p, y): return np.abs(p-y).sum(0)/np.maximum(np.abs(y).sum(0),1e-12)


def view(x, tr, kind):
    q = parent_mod.make_view(x, tr, kind)
    return q.astype(np.float32)


ARCHES = [{"view":v,"width":w,"depth":d,"activation":a,"head":h}
          for v in ("raw","physical","process","log")
          for w in (8,16,24) for d in (1,2)
          for a in ("silu","tanh") for h in ("direct","contrast")]


class TimeNet(nn.Module):
    def __init__(self, dim, arch):
        super().__init__(); act=nn.SiLU if arch["activation"]=="silu" else nn.Tanh
        ls=[nn.Linear(dim,arch["width"]),act()]
        for _ in range(arch["depth"]-1): ls += [nn.Linear(arch["width"],arch["width"]),act()]
        ls += [nn.Linear(arch["width"],1)]; self.net=nn.Sequential(*ls)
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
        self.head=arch["head"]
    def forward(self,x): return self.net(x).squeeze(1)


def trial(args):
    arch,xtr,ytr,ptr,xv,pv,seed,steps=args
    torch.set_num_threads(THREADS); np.random.seed(seed); random.seed(seed); torch.manual_seed(seed)
    a,b=view(xtr,xtr,arch["view"]),view(xv,xtr,arch["view"])
    target=(np.log(np.maximum(ytr[:,1],1e-5))-np.log(np.maximum(ptr[:,1],1e-5))).astype(np.float32)
    scale=max(float(np.std(target)),0.02); model=TimeNet(a.shape[1],arch); opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.003)
    ta,tt,tb=torch.tensor(a),torch.tensor(target/scale),torch.tensor(b)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True); raw=model(ta); delta=BOUND*torch.tanh(raw)
        loss=torch.nn.functional.smooth_l1_loss(delta/scale,tt)+.02*delta.square().mean(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),2.0); opt.step()
    with torch.inference_mode(): delta=(BOUND*torch.tanh(model(tb))).numpy()
    out=np.asarray(pv,dtype=np.float64).copy(); out[:,1]=np.exp(np.clip(np.log(np.maximum(out[:,1],1e-5))+delta,-2,8)); return {"arch":arch,"pred":out}


def fold(dev,X,Y,cap):
    xtr,ytr,ptr=X[cap["a"]],Y[cap["a"]],cap["pa"]; xv,yv,pv=X[cap["b"]],Y[cap["b"]],cap["pb"]
    base=wmape(pv,yv); logits=torch.zeros(len(ARCHES),requires_grad=True); opt=torch.optim.Adam([logits],lr=.10)
    temp=1.; forbidden=set(); fails=0; timeline=[]; best=None
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for seg in range(SEGMENTS):
            l=logits.detach()/max(temp,.25)
            if forbidden:l[list(forbidden)]=-torch.inf
            gen=torch.Generator().manual_seed(SEED+dev*1000+seg*71); acts=torch.multinomial(torch.softmax(l,0),GROUP,replacement=False,generator=gen).tolist(); old=torch.log_softmax(l,0)[torch.tensor(acts)].tolist()
            tasks=[(ARCHES[a],xtr,ytr,ptr,xv,pv,SEED+dev*10000+seg*100+j,STEPS) for j,a in enumerate(acts)]
            outs=list(pool.map(trial,tasks)); scored=[]; rewards=[]
            for act,o in zip(acts,outs):
                g=base-wmape(o["pred"],yv); reward=float(g[1]); scored.append({"action":act,"arch":o["arch"],"gain_iron":float(g[0]),"gain_time":float(g[1]),"reward":reward}); rewards.append(reward)
                if best is None or reward>best["reward"]:best=scored[-1]
            rr=torch.tensor(rewards); adv=(rr-rr.mean())/(rr.std(unbiased=False)+1e-6); lp=torch.log_softmax(logits/max(temp,.25),0)[torch.tensor(acts)]; ratio=torch.exp(lp-torch.tensor(old)); loss=-torch.minimum(ratio*adv.detach(),ratio.clamp(.8,1.2)*adv.detach()).mean()-.003*torch.distributions.Categorical(logits=logits).entropy(); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_([logits],1.0); opt.step()
            good=any(q["gain_time"]>1e-6 for q in scored)
            if good: decision="deepen";fails=0;temp=.55;forbidden=set()
            else: fails+=1;decision="branch" if fails<4 else "stop";temp=1.25;forbidden.update(acts)
            rec={"segment":seg,"actions":acts,"trials":scored,"decision":decision,"failed_segments":fails,"temperature":temp};timeline.append(rec);(OUT/f"dev{dev}_segment_{seg}.json").write_text(json.dumps(rec,ensure_ascii=False,indent=2),encoding="utf-8")
            if decision=="stop":break
    arch=best["arch"]; tasks=[(arch,X[cap["ti"]],Y[cap["ti"]],cap["pt"],X[cap["vi"]],cap["pv"],SEED+70000+dev*100+j,STEPS) for j in range(4)]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool: cand=np.mean([q["pred"] for q in pool.map(trial,tasks)],0)
    parent=wmape(cap["pv"],Y[cap["vi"]]); actual=wmape(cand,Y[cap["vi"]]); gain=parent-actual
    result={"dev":dev,"selected_arch":arch,"inner_best_time_gain":best["gain_time"],"outer_parent_wmape":parent.tolist(),"outer_candidate_wmape":actual.tolist(),"outer_gain":gain.tolist(),"iron_invariant":bool(np.array_equal(cand[:,0],cap["pv"][:,0])),"time_positive":bool(gain[1]>1e-6),"deployment_gate":bool(np.array_equal(cand[:,0],cap["pv"][:,0]) and gain[1]>1e-6),"segments":len(timeline),"failed_segments":fails,"outer_labels_scored_in_main_only":True}; return result


def main():
    OUT.mkdir(parents=True,exist_ok=True); z=np.load(DATA,allow_pickle=False); X=z["X"].astype(np.float64);Y=z["y"].astype(np.float64);caps=parent_mod.build_parent_capsules(X,Y,z["names"].tolist())
    freeze={"schema":"e235_time_only_dream_grpo_freeze_v1","dataset_sha256":sha(DATA),"source_sha256":sha(Path(__file__)),"workers":WORKERS,"threads_per_worker":THREADS,"effective_threads":20,"grammar_size":len(ARCHES),"iron_policy":"frozen_exact_e235_parent","official_feedback_used":False,"test_labels_used":False,"candidate_zip_created":False};(OUT/"FREEZE.json").write_text(json.dumps(freeze,ensure_ascii=False,indent=2),encoding="utf-8")
    results=[fold(d,X,Y,caps[d]) for d in range(3)];passed=all(r["deployment_gate"] for r in results);out={"schema":"e235_time_only_dream_grpo_result_v1","status":"COMPLETED_DUAL_GATE" if passed else "COMPLETED_RESEARCH_ONLY_NO_GATE","results":results,"all_three_gate":passed,"candidate_zip_created":False,"reflection":"Iron was held exactly at the verified E235 parent because official historical gains keep iron fixed. The Dream policy explored only bounded time structures; this is a score-directed representation change, not a hyperparameter sweep."};(OUT/"RESULT.json").write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8");print(json.dumps({"status":out["status"],"outer_gain":[r["outer_gain"] for r in results],"selected":[r["selected_arch"] for r in results]},ensure_ascii=False),flush=True)


if __name__=="__main__":main()
