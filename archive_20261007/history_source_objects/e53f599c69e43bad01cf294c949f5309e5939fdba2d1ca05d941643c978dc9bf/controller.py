"""Replay controller for v20 structural interaction proposals.

The policy only updates from rows returned by completed workers.  An unknown
candidate has no score, and the resulting state hash is included in every next
action id.  This is a bounded Dream-RSI-style replay policy, not a claim of
full Dream-RSI/RRSI or GRPO.
"""
from __future__ import annotations
import copy, hashlib, json
from pathlib import Path
from typing import Any
import numpy as np

STATUS = "single_selection_oof_structural_v20"

def canon(x: Any) -> str: return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
def sha_obj(x: Any) -> str: return hashlib.sha256(canon(x).encode()).hexdigest()

def corrected_wmape(pred, true_y):
    pred=np.asarray(pred,np.float64); true_y=np.asarray(true_y,np.float64)
    if pred.shape != true_y.shape or pred.ndim != 2: raise ValueError("pred/true_y shape")
    return np.abs(pred-true_y).sum(0) / np.maximum(np.abs(true_y).sum(0),1e-12)

class StructuralController:
    def __init__(self, seed=20261005, state=None):
        if state is None:
            self.state={"version":1,"status":STATUS,"step":0,"observations":[],"rank_w":[0.,0.,0.,0.,0.],"rng_seed":int(seed)}
            self.rng=np.random.default_rng(seed)
        else:
            self.state=copy.deepcopy(state)
            if self.state.get("status") != STATUS: raise ValueError("state status")
            self.rng=np.random.default_rng(); self.rng.bit_generator.state=copy.deepcopy(self.state["rng_state"])
        self._sync()
    def _sync(self):
        body={k:v for k,v in self.state.items() if k not in ("state_sha256","rng_state")}; self.state["state_sha256"]=sha_obj(body)
    def state_hash(self): return self.state["state_sha256"]
    def _utility(self,row):
        if not row.get("observed") or row.get("gain") is None: return -float("inf")
        g=np.asarray(row["gain"],float); return float(np.mean(g))
    def _feat(self,s):
        return np.asarray([float(s.get("pair_top_k",6)),float(s.get("head_width",64)),float(s.get("pair_scale",.035)),float(s.get("lr",.002)),float(s.get("gate_lr",.02))])
    def propose(self,segment,count=3):
        before=self.state_hash(); hist=self.state["observations"]; valid=[r for r in hist if r.get("observed") and r.get("gain") is not None]
        elite=sorted(valid,key=self._utility,reverse=True)[:max(1,min(3,len(valid)))]
        rw=np.asarray(self.state.get("rank_w",[0.,0.,0.,0.,0.]),float); out=[]; seen=set()
        for j in range(int(count)):
            if elite:
                base=elite[j%len(elite)]["spec"]
                k=int(np.clip(round(base.get("pair_top_k",6))+int(np.sign(rw[0]))*(j%2)+int(self.rng.choice([-1,0,1])),2,10))
                width=int(base.get("head_width",64) if j==0 else self.rng.choice([48,64,96,128]))
                scale=float(np.clip(base.get("pair_scale",.035)*(1+.2*np.tanh(rw[2]))+self.rng.normal(0,.002),.015,.08))
                lr=float(np.clip(base.get("lr",.002)*np.exp(.4*np.tanh(rw[3])),.0005,.008)); glr=float(np.clip(base.get("gate_lr",.02)*np.exp(.4*np.tanh(rw[4])),.005,.08))
                mode="feedback_mutation"
            else:
                k=int(self.rng.choice([3,4,6,8])); width=int(self.rng.choice([48,64,96])); scale=float(self.rng.choice([.025,.035,.05])); lr=float(self.rng.choice([.001,.002,.004])); glr=float(self.rng.choice([.01,.02,.04])); mode="seed_exploration"
            spec={"pair_top_k":k,"head_width":width,"pair_scale":round(scale,7),"lr":round(lr,7),"gate_lr":round(glr,7),"proposal_mode":mode}
            aid=sha_obj({"status":STATUS,"segment":int(segment),"slot":j,"state_before":before,"spec":spec})
            if aid in seen or any(aid==r.get("action_id") for r in hist): spec["pair_scale"]=round(scale+1e-5*(j+1),7); aid=sha_obj({"status":STATUS,"segment":int(segment),"slot":j,"state_before":before,"spec":spec})
            seen.add(aid); out.append({"status":STATUS,"segment":int(segment),"slot":j,"action_id":aid,"state_before":before,"spec":spec})
        return out
    def observe(self,rows,segment):
        self.state["observations"].extend(copy.deepcopy(rows)); obs=[r for r in self.state["observations"] if r.get("observed") and r.get("gain") is not None]
        if len(obs)>=2:
            w=np.zeros(5)
            for i in range(len(obs)):
                for j in range(i):
                    d=self._feat(obs[i]["spec"])-self._feat(obs[j]["spec"]); w += d if self._utility(obs[i])>=self._utility(obs[j]) else -d
            self.state["rank_w"]=(w/max(1,len(obs)*(len(obs)-1)//2)).tolist()
        self.state["step"]=int(segment)+1; self.state["last_observed_action_ids"]=[str(r["action_id"]) for r in rows]; self.state["rng_state"]=copy.deepcopy(self.rng.bit_generator.state); self._sync()
    def save(self,path):
        p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); self.state["rng_state"]=copy.deepcopy(self.rng.bit_generator.state); self._sync(); p.write_text(json.dumps(self.state,indent=2,ensure_ascii=False),encoding="utf-8")
    @classmethod
    def load(cls,path): return cls(state=json.loads(Path(path).read_text(encoding="utf-8")))
