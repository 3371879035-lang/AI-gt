"""Round29-A: shared log-space dual-target residual network.

Each outer fold fits a fold-local Anchor and a small shared MLP on legal furnace
features plus Anchor logs. The two heads predict log(time/Anchor_time) and
log(iron/Anchor_iron); a coupling term penalizes disagreement between their
residual errors. The final model is refit on the full outer-training subset for
the inner-selected epoch count. It applies a fixed 0.25 shrink and +/-0.20 log
correction bound to the frozen R25 parent. No test labels, official score, RL,
post-hoc weighting, ZIP, or upload.
"""
from __future__ import annotations
from pathlib import Path
import json, hashlib, os, sys, time
import numpy as np
from threadpoolctl import threadpool_limits
from concurrent.futures import ThreadPoolExecutor

# Keep CPU deterministic and avoid accidental GPU use.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import torch
from torch import nn

torch.set_num_threads(1)
SRC = Path(r"D:\AI+钢铁\work\repro\overnight.py")
ROOT = Path(r"D:\AI+钢铁\research\overnight_20260929")
CACHE = ROOT / "pool"
head = SRC.read_text(encoding="utf-8").split("T0 = time.time()")[0]
ns = {"__name__": "round29a_dual_log_residual"}
exec(compile(head, str(SRC), "exec"), ns)
sys.path.insert(0, str(Path(r"D:\AI+钢铁\repro_repo\work\v20y_final_20260926")))
from core import Anchor

FOLDS = ("dev0", "dev1", "dev2")
BASE_SEEDS = (260927, 260928, 260931, 260932, 260933, 260934)
RG_SEEDS = (260957, 260958)
R25_RATIO = ("round25", 260960)
RATIO_EXTRA = ("round24", 260959)
MIN_EPOCHS = 40
MAX_EPOCHS = 220
PATIENCE = 25
COUPLING = 0.25
SHRINK = 0.25
CORR_CLIP = 0.20
OUT = ROOT / "round29a_dual_log_residual.json"
LOG = ROOT / "round29a_stdout.log"
CONFIGS = (
    {"name": "dual_log_residual_w8", "width": 8, "seed": 260965},
    {"name": "dual_log_residual_w16", "width": 16, "seed": 260966},
)


def say(msg):
    print(msg, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(str(msg) + "\n")


def npz_time(path, key="time"):
    with np.load(path, allow_pickle=False) as z:
        arr = np.asarray(z[key], dtype=float).copy()
    if not np.isfinite(arr).all() or (arr <= 0).any():
        raise ValueError(f"invalid time cache {path}")
    return arr


def load_ratio(tag, seed, fold):
    path = CACHE / f"{tag}_ratio32__{seed}__{fold}.npz"
    with np.load(path, allow_pickle=False) as z:
        ratio = np.asarray(z["ratio"], dtype=float)
        anchor = np.asarray(z["anchor_valid"], dtype=float)
        selected = int(z["selected_epochs"]); minimum = int(z["minimum_epochs"])
    if selected < minimum or selected < 40:
        raise ValueError(f"illegal ratio selector {path}")
    pred = ratio * anchor
    if not np.isfinite(pred).all() or (pred <= 0).any():
        raise ValueError(f"invalid ratio pred {path}")
    return pred


def parent_time(fold):
    md = np.asarray(ns["MDV2"][fold], dtype=float)
    members = [np.asarray(ns["cached_time"]("base", s, fold), dtype=float) for s in BASE_SEEDS]
    for s in RG_SEEDS:
        members.append(npz_time(CACHE / f"round21_rg12__{s}__{fold}.npz"))
    members.append(load_ratio(*R25_RATIO, fold))
    out = 0.5 * md + 0.5 * np.mean(members, axis=0)
    if not np.isfinite(out).all() or (out <= 0).any():
        raise ValueError("invalid R25 time")
    return out


def parent_iron(fold):
    if fold in ("dev0", "dev1"):
        p = Path(r"D:\AI+钢铁\repro_repo\work\structural_dream_20260927_r03\runs") / fold / "champion_development_reference.npz"
    else:
        p = Path(r"D:\AI+钢铁\repro_repo\work\structural_dream_20260927_r11_logsmooth\runs\dev2\champion_development_reference.npz")
    with np.load(p, allow_pickle=False) as z:
        arr = np.asarray(z["pred"][:, 0], dtype=float)
    if not np.isfinite(arr).all() or (arr <= 0).any():
        raise ValueError(f"invalid parent iron {p}")
    return arr


def make_features(train_x, apply_x, anchor_train, anchor_apply):
    # Standardization parameters come from outer-train rows only.
    mean = np.nanmedian(train_x, axis=0)
    q1 = np.nanpercentile(train_x, 25, axis=0)
    q3 = np.nanpercentile(train_x, 75, axis=0)
    scale = np.maximum(q3 - q1, 1e-6)
    ztr = np.clip((train_x - mean) / scale, -8.0, 8.0)
    zva = np.clip((apply_x - mean) / scale, -8.0, 8.0)
    atr = np.log(np.maximum(anchor_train, 1e-8))
    ava = np.log(np.maximum(anchor_apply, 1e-8))
    am = np.nanmedian(atr, axis=0); ascale = np.maximum(np.nanpercentile(atr,75,axis=0)-np.nanpercentile(atr,25,axis=0), 1e-6)
    atr = np.clip((atr-am)/ascale, -6.0, 6.0); ava = np.clip((ava-am)/ascale, -6.0, 6.0)
    ftr = np.nan_to_num(np.c_[ztr, atr], nan=0.0, posinf=8.0, neginf=-8.0)
    fva = np.nan_to_num(np.c_[zva, ava], nan=0.0, posinf=8.0, neginf=-8.0)
    return ftr.astype(np.float32), fva.astype(np.float32)


class SharedResidualNet(nn.Module):
    def __init__(self, dim, width):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(dim, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh())
        self.head = nn.Linear(width, 2)
    def forward(self, x):
        return self.head(self.shared(x))


def loss_fn(pred, target):
    mse = torch.mean((pred - target) ** 2)
    coupling = torch.mean(((pred[:, 0] - pred[:, 1]) - (target[:, 0] - target[:, 1])) ** 2)
    return mse + COUPLING * coupling


def train_net(xtr, ytr, width, seed):
    # Chronological inner tail held back solely for epoch selection.
    torch.manual_seed(seed); np.random.seed(seed)
    n = len(xtr); nv = max(96, int(round(n * 0.15))); nfit = n - nv
    if nfit < 100: raise ValueError("outer train too small")
    xt = torch.from_numpy(xtr[:nfit]); yt = torch.from_numpy(ytr[:nfit])
    xv = torch.from_numpy(xtr[nfit:]); yv = torch.from_numpy(ytr[nfit:])
    m = SharedResidualNet(xtr.shape[1], width)
    opt = torch.optim.Adam(m.parameters(), lr=0.006, weight_decay=2e-4)
    best = float("inf"); best_epoch = MIN_EPOCHS; wait = 0; curve=[]
    for epoch in range(1, MAX_EPOCHS + 1):
        m.train(); opt.zero_grad(); pred = m(xt); loss = loss_fn(pred, yt); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0); opt.step()
        m.eval()
        with torch.no_grad(): vloss = float(loss_fn(m(xv), yv).item()); tloss = float(loss.item())
        if epoch == 1 or epoch % 5 == 0:
            curve.append({"epoch": epoch, "train_loss": tloss, "inner_loss": vloss})
        if vloss < best - 1e-6:
            best = vloss; best_epoch = epoch; wait = 0
        else: wait += 1
        if epoch >= MIN_EPOCHS and wait >= PATIENCE: break
    selected = max(MIN_EPOCHS, min(MAX_EPOCHS, best_epoch))
    # Fresh model fit on all outer-training rows for selected epochs.
    torch.manual_seed(seed); np.random.seed(seed)
    final = SharedResidualNet(xtr.shape[1], width)
    opt = torch.optim.Adam(final.parameters(), lr=0.006, weight_decay=2e-4)
    xtall = torch.from_numpy(xtr); ytall = torch.from_numpy(ytr)
    final.train()
    for _ in range(selected):
        opt.zero_grad(); pred = final(xtall); loss = loss_fn(pred, ytall); loss.backward(); torch.nn.utils.clip_grad_norm_(final.parameters(), 2.0); opt.step()
    final.eval()
    with torch.no_grad(): train_pred = final(xtall).numpy();
    return final, selected, curve, best, train_pred, {"inner_rows": nv, "fit_rows": nfit, "actual_inner_epochs": epoch}


def wmape(y, pred): return float(np.abs(y - pred).sum() / np.abs(y).sum())


def fit_one(cfg, fold):
    tr, va = ns["FOLDS"][fold]
    train_df = ns["frames"].iloc[tr].copy(); valid_df = ns["frames"].iloc[va].copy()
    with threadpool_limits(limits=1):
        anchor = Anchor(historical=False).fit(train_df)
        anchor_tr = np.asarray(anchor.predict(train_df), dtype=float)
        anchor_va = np.asarray(anchor.predict(valid_df), dtype=float)
    ytr = np.asarray(ns["Y"][tr], dtype=float); yva = np.asarray(ns["Y"][va], dtype=float)
    if not np.isfinite(anchor_tr).all() or not np.isfinite(anchor_va).all() or (anchor_tr <= 0).any() or (anchor_va <= 0).any():
        raise ValueError("invalid Anchor")
    xtr_raw = np.asarray(ns["X"][tr], dtype=float); xva_raw = np.asarray(ns["X"][va], dtype=float)
    xtr, xva = make_features(xtr_raw, xva_raw, anchor_tr, anchor_va)
    target_tr = np.log(np.maximum(ytr, 1e-8) / np.maximum(anchor_tr, 1e-8)).astype(np.float32)
    target_va = np.log(np.maximum(yva, 1e-8) / np.maximum(anchor_va, 1e-8)).astype(np.float32)
    model, selected, curve, best_inner, train_res, train_meta = train_net(xtr, target_tr, cfg["width"], cfg["seed"] + FOLDS.index(fold))
    with torch.no_grad(): valid_res = model(torch.from_numpy(xva)).numpy()
    # R25 parent predictions and fixed product-like correction for both targets.
    pt = parent_time(fold); pi = parent_iron(fold)
    anchor_t = anchor_va[:, 1]; anchor_i = anchor_va[:, 0]
    parent_res = np.c_[np.log(np.maximum(pi,1e-8)/np.maximum(anchor_i,1e-8)), np.log(np.maximum(pt,1e-8)/np.maximum(anchor_t,1e-8))]
    # Network output order is [iron,time]. Apply bounded correction toward it.
    correction = np.clip(valid_res - parent_res, -CORR_CLIP, CORR_CLIP)
    cand_i = pi * np.exp(SHRINK * correction[:,0]); cand_t = pt * np.exp(SHRINK * correction[:,1])
    train_parent_i = np.asarray(ns["Y"][tr,0],float) # only for diagnostics
    train_parent_t = np.asarray(ns["Y"][tr,1],float)
    # Residual train diagnostics compare network output to anchor ratio; no holdout labels are used in fitting.
    train_res_w_i = wmape(ytr[:,0], anchor_tr[:,0]*np.exp(np.clip(train_res[:,0],-CORR_CLIP,CORR_CLIP)))
    train_res_w_t = wmape(ytr[:,1], anchor_tr[:,1]*np.exp(np.clip(train_res[:,1],-CORR_CLIP,CORR_CLIP)))
    # Holdout parent/candidate WMAPEs for both targets and combined official-style delta.
    pi_w=wmape(yva[:,0],pi); ci_w=wmape(yva[:,0],cand_i); pt_w=wmape(yva[:,1],pt); ct_w=wmape(yva[:,1],cand_t)
    train_outer_gap=float((ci_w- train_res_w_i + ct_w-train_res_w_t)/2.0)
    return {"config":cfg["name"],"seed":cfg["seed"],"fold":fold,"width":cfg["width"],"epochs":selected,"min_epochs":MIN_EPOCHS,"best_inner_loss":best_inner,"inner_meta":train_meta,"curve":curve,"train_residual_wmape_iron":train_res_w_i,"train_residual_wmape_time":train_res_w_t,"outer_parent_wmape_iron":pi_w,"outer_candidate_wmape_iron":ci_w,"outer_parent_wmape_time":pt_w,"outer_candidate_wmape_time":ct_w,"score_delta_iron_vs_r25":50*(pi_w-ci_w),"score_delta_time_vs_r25":50*(pt_w-ct_w),"score_delta_total_vs_r25":50*((pi_w-ci_w)+(pt_w-ct_w)),"mae_delta_iron_vs_r25":float(np.mean(np.abs(yva[:,0]-cand_i))-np.mean(np.abs(yva[:,0]-pi))),"mae_delta_time_vs_r25":float(np.mean(np.abs(yva[:,1]-cand_t))-np.mean(np.abs(yva[:,1]-pt))),"train_to_outer_gap":train_outer_gap,"correction_min":float(correction.min()),"correction_max":float(correction.max()),"finite":bool(np.isfinite(cand_i).all() and np.isfinite(cand_t).all()),"positive":bool((cand_i>0).all() and (cand_t>0).all()),"anchor_finite":bool(np.isfinite(anchor_va).all()),"candidate_time_min":float(cand_t.min()),"candidate_time_max":float(cand_t.max())}


def main():
    LOG.write_text("", encoding="utf-8")
    say(f"ROUND29A start configs={[(c['name'],c['width'],c['seed']) for c in CONFIGS]} parent=R25 coupling={COUPLING} shrink={SHRINK}")
    rows=[]
    for cfg in CONFIGS:
        for fold in FOLDS:
            try:
                row=fit_one(cfg,fold); rows.append(row); say("ROUND29A fit "+json.dumps(row,ensure_ascii=False,separators=(',',':')))
            except Exception as e:
                row={"config":cfg["name"],"seed":cfg["seed"],"fold":fold,"error":f"{type(e).__name__}: {str(e)[:300]}"}; rows.append(row); say("ROUND29A FAIL "+json.dumps(row,ensure_ascii=False))
    summary={}
    for cfg in CONFIGS:
        rr=[r for r in rows if r.get("config")==cfg["name"] and "score_delta_total_vs_r25" in r]
        totals=[r["score_delta_total_vs_r25"] for r in rr]; times=[r["score_delta_time_vs_r25"] for r in rr]; irons=[r["score_delta_iron_vs_r25"] for r in rr]
        summary[cfg["name"]]={"seed":cfg["seed"],"fold_total_deltas_vs_r25":totals,"fold_time_deltas_vs_r25":times,"fold_iron_deltas_vs_r25":irons,"mean_total":float(np.mean(totals)) if totals else None,"worst_total":float(min(totals)) if totals else None,"all_fold_positive_total":bool(totals and all(x>0 for x in totals)),"valid":bool(rr and all(r["finite"] and r["positive"] for r in rr)),"epochs":[r["epochs"] for r in rr],"train_outer_gaps":[r["train_to_outer_gap"] for r in rr]}
    result={"round":"29A","proposal":str(ROOT/"ROUND29A_PROPOSAL.json"),"rows":rows,"summary":summary,"comparison_boundary":"LOCAL ONLY: exact held-out development deltas versus frozen R25; no official score/test labels.","no_test_labels_for_fitting":True,"no_official_score":True,"no_rl":True,"no_zip":True,"fixed_configs_before_scoring":True}
    OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8"); say("ROUND29A done; no candidate ZIP created")

if __name__ == "__main__": main()

