from __future__ import annotations

"""E235-parent-corrected model-led Dream/GRPO search.

The earlier Dream runs used a W07 research reference.  This run first rebuilds
the E235 warm-parent on each inner split from fit rows only, then lets a finite
categorical policy sample typed residual structures.  Workers see fit labels
only; outer labels are scored in the parent process after the recipe is sealed.
The worker contract is exactly 10 processes x 2 torch threads = 20 CPU threads.
"""

import copy, hashlib, importlib.util, json, random, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

OUT = Path(r"D:\AI+钢铁4\research\overnight_cpu_20261005\e235_parent_dream_run_20261005_0220b")
DATA_ROOT = Path(r"D:\AI+钢铁2\research\20261002_until22")
SNAP = DATA_ROOT / "snapshots" / "19c608ff0c59b37bfb9b"
DATA = DATA_ROOT / "data" / "dataset.npz"
W07 = DATA_ROOT / "data" / "parents_w07"
E235_ART = DATA_ROOT / "artifacts"
YARD = Path(r"D:\AI+钢铁1\HANDOVER_SUBMIT\02_code_materials\E235_DEV_YARDSTICK")
SEED = 20261005
WORKERS, THREADS = 10, 2
MAX_SEGMENTS, GROUP = 8, 4
TRAIN_STEPS = 220


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def wmape(pred, y):
    return np.abs(np.asarray(pred) - np.asarray(y)).sum(0) / np.maximum(np.abs(y).sum(0), 1e-12)


def metric(pred, y):
    w = wmape(pred, y)
    return {"wmape_iron": float(w[0]), "wmape_time": float(w[1]),
            "score": float(100 - 50 * w.sum()), "mae": np.abs(pred-y).mean(0).tolist()}


def make_view(x, train, view):
    x = np.asarray(x, np.float32); train = np.asarray(train, np.float32)
    body, cat = x[:, :21], x[:, 21:22]; tbody = train[:, :21]
    med = np.median(tbody, 0, keepdims=True)
    mad = np.median(np.abs(tbody-med), 0, keepdims=True)
    z = np.clip(np.nan_to_num((body-med)/np.maximum(1.4826*mad, 1e-4)), -8, 8)
    eps = 1e-3
    derived = np.c_[
        z[:, 11]/(np.abs(z[:, 1])+np.abs(z[:, 2])+eps),
        z[:, 3]/(np.abs(z[:, 0])+eps),
        z[:, 19]/(np.abs(z[:, 5])+np.abs(z[:, 10])+eps),
        z[:, 4]*z[:, 14], z[:, 17]/(np.abs(z[:, 18])+eps),
        z[:, 9]/(np.abs(z[:, 11])+eps), z[:, 8]/(np.abs(z[:, 11])+eps)]
    if view == "raw": q = z
    elif view == "physical": q = np.c_[z, derived]
    elif view == "process": q = np.c_[z[:, [0,3,5,7,10,12,14,16,18]],
                                      z[:, [1,2,4,6,8,9,11,13,15,17,19,20]],
                                      derived, z[:, 5:6]*z[:, 18:19]]
    else: q = np.c_[np.sign(z)*np.log1p(np.abs(z)), derived]
    one = np.c_[(cat <= 1).astype(np.float32), (cat > 1).astype(np.float32)]
    return np.c_[q, one].astype(np.float32)


def encode(y, p, coord):
    ly, lp = np.log(np.maximum(y, 1e-5)), np.log(np.maximum(p, 1e-5))
    if coord == "independent": return (ly-lp).astype(np.float32)
    if coord == "orthogonal": return np.c_[ly[:,1]-lp[:,1], (ly[:,0]-.35*ly[:,1])-(lp[:,0]-.35*lp[:,1])].astype(np.float32)
    return np.c_[.5*((ly[:,0]+ly[:,1])-(lp[:,0]+lp[:,1])), (ly[:,1]-ly[:,0])-(lp[:,1]-lp[:,0])].astype(np.float32)


def decode(c, p, coord):
    lp = np.log(np.maximum(p, 1e-5))
    if coord == "independent": z = lp+c
    elif coord == "orthogonal": z = np.c_[lp[:,0]+c[:,1]+.35*c[:,0], lp[:,1]+c[:,0]]
    else: z = np.c_[lp[:,0]+c[:,0]-.5*c[:,1], lp[:,1]+c[:,0]+.5*c[:,1]]
    return np.exp(np.clip(z, -2, 8)).astype(np.float64)


ARCHES = [
    {"view": v, "coord": c, "width": w, "depth": d, "activation": a}
    for v in ("raw", "physical", "process", "log")
    for c in ("independent", "orthogonal", "level_contrast")
    for w in (8, 16, 24)
    for d in (1, 2)
    for a in ("silu", "tanh")
]


class ResidualNet(nn.Module):
    def __init__(self, dim, arch):
        super().__init__()
        act = nn.SiLU if arch["activation"] == "silu" else nn.Tanh
        layers = [nn.Linear(dim, arch["width"]), act()]
        for _ in range(arch["depth"]-1): layers += [nn.Linear(arch["width"], arch["width"]), act()]
        layers.append(nn.Linear(arch["width"], 2)); self.body = nn.Sequential(*layers)
        # The deployed correction starts at the frozen E235 parent.
        nn.init.zeros_(self.body[-1].weight); nn.init.zeros_(self.body[-1].bias)

    def forward(self, x): return self.body(x)


def train_trial(args):
    arch, xtr, ytr, ptr, xv, pv, seed, steps = args
    torch.set_num_threads(THREADS)
    np.random.seed(int(seed)); random.seed(int(seed)); torch.manual_seed(int(seed))
    a = make_view(xtr, xtr, arch["view"]); b = make_view(xv, xtr, arch["view"])
    target = encode(ytr, ptr, arch["coord"])
    scale = np.maximum(np.std(target, 0, keepdims=True), 0.02).astype(np.float32)
    model = ResidualNet(a.shape[1], arch)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.003)
    ta, tt, tb = torch.tensor(a), torch.tensor(target/scale), torch.tensor(b)
    for _ in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        raw = model(ta)
        # Fixed contract: small smooth residual, dual target, and a shared-coordinate penalty.
        bounded = 0.004 * torch.tanh(raw)
        loss = torch.nn.functional.smooth_l1_loss(bounded/torch.tensor(scale), tt)
        loss = loss + 0.02 * (bounded.square().mean())
        loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
    with torch.inference_mode():
        c = (0.004 * torch.tanh(model(tb)).numpy())
    pred = decode(c, pv, arch["coord"])
    return {"arch": arch, "pred": pred}


def load_warm_module():
    sys.path.insert(0, str(SNAP))
    spec = importlib.util.spec_from_file_location("e235_warm_sharpness", SNAP / "warm_sharpness.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def build_parent_capsules(X, Y, names):
    """Rebuild E235 selection/refit parent predictions without outer labels."""
    warm = load_warm_module(); torch.set_num_threads(2)
    capsules = {}
    for dev in range(3):
        wp = np.load(W07/f"dev{dev}"/"predictions.npz", allow_pickle=False)
        ti, vi = wp["train_idx"].astype(int), wp["valid_idx"].astype(int)
        a, b = wp["selection_train_idx"].astype(int), wp["selection_valid_idx"].astype(int)
        manifest = DATA_ROOT/"data"/"warm_experts"/f"dev{dev}"/"manifest.json"
        base = dict(objective="pooled", max_epochs=80, learning_rate=.0003,
                    sharp_radius=.05, batch_size=128, warm_manifest_path=str(manifest))
        sel_cfg = dict(base, fit_idx=a.tolist(), query_idx=b.tolist())
        sel = warm.fit_predict(sel_cfg, X[a], Y[a], wp["selection_train_oof"],
                               X[b], wp["selection_valid_pred"], names, 261002,
                               selection_y=Y[b])
        ref_cfg = dict(base, fit_idx=ti.tolist(), query_idx=vi.tolist())
        ref = warm.fit_predict(ref_cfg, X[ti], Y[ti], wp["train_oof"],
                               X[vi], wp["valid_pred"], names, 261002,
                               selected_settings=sel["selected_settings"])
        yard = np.load(YARD/f"E235_dev{dev}.npz", allow_pickle=False)
        retrain_diff = float(np.max(np.abs(ref["prediction"]-yard["pred"])))
        # The saved E235 prediction is the sealed outer incumbent.  A fresh
        # fit-only reconstruction is allowed to differ slightly because the
        # original worker's complete optimizer/RNG state is not being reused;
        # the difference is recorded rather than silently called exact.
        if not np.isfinite(retrain_diff) or retrain_diff > 1e-2:
            raise RuntimeError(f"E235 capsule reconstruction diverged dev{dev}: {retrain_diff}")
        # After the policy is frozen, the deployment parent must be the saved
        # E235 model itself, not a fresh refit whose optimizer/RNG state is not
        # available.  This makes the final outer baseline exact to the yardstick.
        saved = warm.JointExperts.load(E235_ART/f"E235_WarmExpertSharpness__dev{dev}"/"model.pt")
        exact_pt = saved.predict(X[ti], wp["train_oof"])
        exact_pv = saved.predict(X[vi], wp["valid_pred"])
        exact_diff = float(np.max(np.abs(exact_pv-yard["pred"])))
        if not np.isfinite(exact_diff) or exact_diff > 1e-10:
            raise RuntimeError(f"saved E235 parent mismatch dev{dev}: {exact_diff}")
        capsules[dev] = dict(a=a,b=b,ti=ti,vi=vi,
                             pa=sel["train_prediction"], pb=sel["prediction"],
                             pt=exact_pt, pv=exact_pv,
                             retrain_maxdiff=retrain_diff, maxdiff=exact_diff,
                             selected=sel["selected_settings"])
    return capsules


def policy_fold(dev, X, Y, cap):
    xtr, ytr, ptr = X[cap["a"]], Y[cap["a"]], cap["pa"]
    xv, yv, pv = X[cap["b"]], Y[cap["b"]], cap["pb"]
    parent = wmape(pv, yv)
    logits = torch.zeros(len(ARCHES), requires_grad=True); opt = torch.optim.Adam([logits], lr=.10)
    rng = np.random.default_rng(SEED+dev); forbidden=set(); temperature=1.; fails=0; timeline=[]; best=None
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for seg in range(MAX_SEGMENTS):
            l = logits.detach()/max(temperature,.25)
            if forbidden: l[list(forbidden)] = -torch.inf
            gen = torch.Generator().manual_seed(SEED+dev*1000+seg*73)
            acts = torch.multinomial(torch.softmax(l,0), GROUP, replacement=False, generator=gen).tolist()
            old = torch.log_softmax(l,0)[torch.tensor(acts)].tolist()
            tasks = [(ARCHES[a], xtr, ytr, ptr, xv, pv, SEED+dev*10000+seg*100+j, TRAIN_STEPS) for j,a in enumerate(acts)]
            outs = list(pool.map(train_trial, tasks)); scored=[]; rewards=[]
            for act, out in zip(acts, outs):
                g = parent-wmape(out["pred"], yv); reward=float(np.min(g)+.25*np.mean(g))
                row={"action":act,"arch":out["arch"],"gain_vs_e235_inner":g.tolist(),"reward":reward}; scored.append(row); rewards.append(reward)
                if best is None or reward>best["reward"]: best=row
            rr=torch.tensor(rewards,dtype=torch.float32); adv=(rr-rr.mean())/(rr.std(unbiased=False)+1e-6)
            lp=torch.log_softmax(logits/max(temperature,.25),0)[torch.tensor(acts)]; ratio=torch.exp(lp-torch.tensor(old)); clipped=ratio.clamp(.8,1.2)
            entropy=torch.distributions.Categorical(logits=logits).entropy(); loss=-torch.minimum(ratio*adv.detach(),clipped*adv.detach()).mean()-.003*entropy
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_([logits],1.0); opt.step()
            dual=any(np.all(np.asarray(q["gain_vs_e235_inner"])>1e-6) for q in scored)
            if dual: decision="deepen"; fails=0; temperature=.55; forbidden=set()
            else: fails+=1; decision="branch" if fails<4 else "stop"; temperature=1.25; forbidden.update(acts)
            rec={"segment":seg,"actions":acts,"trials":scored,"decision":decision,"failed_segments":fails,"temperature":temperature,"policy_logits_sha256":hashlib.sha256(logits.detach().numpy().tobytes()).hexdigest()}
            timeline.append(rec)
            (OUT/f"dev{dev}_segment_{seg}.json").write_text(json.dumps(rec,ensure_ascii=False,indent=2),encoding="utf-8")
            if decision=="stop": break
    # Frozen recipe is selected only from the inner parent-relative evidence.
    arch=best["arch"]
    tasks=[(arch,X[cap["ti"]],Y[cap["ti"]],cap["pt"],X[cap["vi"]],cap["pv"],SEED+70000+dev*100+j,TRAIN_STEPS) for j in range(4)]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool: preds=[q["pred"] for q in pool.map(train_trial,tasks)]
    cand=np.mean(preds,0); base=wmape(cap["pv"],Y[cap["vi"]]); out=wmape(cand,Y[cap["vi"]]); gain=base-out
    result={"dev":dev,"selected_arch":arch,"inner_parent_wmape":parent.tolist(),"inner_best_gain":best["gain_vs_e235_inner"],"outer_parent_wmape":base.tolist(),"outer_candidate_wmape":out.tolist(),"outer_gain":gain.tolist(),"both_positive":bool(np.all(gain>1e-6)),"segments":len(timeline),"failed_segments":fails,"e235_parent_maxdiff":cap["maxdiff"],"e235_retrain_parent_maxdiff":cap["retrain_maxdiff"],"outer_labels_scored_in_main_only":True}
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    z=np.load(DATA,allow_pickle=False); X=z["X"].astype(np.float64); Y=z["y"].astype(np.float64); names=z["names"].tolist()
    freeze={"schema":"e235_parent_dream_grpo_freeze_v1","dataset_sha256":sha(DATA),"source_sha256":sha(Path(__file__)),"workers":WORKERS,"threads_per_worker":THREADS,"effective_threads":WORKERS*THREADS,"grammar_size":len(ARCHES),"official_feedback_used":False,"test_labels_used":False,"external_pretrained_used":False,"candidate_zip_created":False}
    (OUT/"FREEZE.json").write_text(json.dumps(freeze,ensure_ascii=False,indent=2),encoding="utf-8")
    caps=build_parent_capsules(X,Y,names)
    (OUT/"PARENT_CAPSULE.json").write_text(json.dumps({str(k):{"maxdiff":v["maxdiff"],"retrain_maxdiff":v["retrain_maxdiff"],"selected":v["selected"]} for k,v in caps.items()},ensure_ascii=False,indent=2),encoding="utf-8")
    results=[policy_fold(d,X,Y,caps[d]) for d in range(3)]
    passed=all(r["both_positive"] for r in results)
    out={"schema":"e235_parent_dream_grpo_result_v1","status":"COMPLETED_DUAL_GATE" if passed else "COMPLETED_RESEARCH_ONLY_NO_GATE","results":results,"all_three_dual_positive":passed,"candidate_zip_created":False,"source":freeze,"reflection":"This is the first Dream run whose parent is reproduced E235 on each inner split and whose sealed outer parent matches the verified E235 yardstick. Four prior W07-relative failures are not counted as evidence against E235."}
    (OUT/"RESULT.json").write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"status":out["status"],"outer_gain":[r["outer_gain"] for r in results],"selected":[r["selected_arch"] for r in results]},ensure_ascii=False),flush=True)


if __name__ == "__main__": main()
