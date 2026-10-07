from __future__ import annotations

"""Self-Dream GRPO over zero-gated, parent-relative dual-target corrections.

The parent is a frozen zero-correction anchor.  A policy samples typed residual
coordinates, physical feature views, gate topology, and a strict correction
bound.  Fresh workers train only on an inner training split; the main process
computes inner parent-relative rewards and updates the policy.  Outer labels are
never sent to workers and are read only after the recipe is frozen.
"""

import hashlib
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
DATA = Path(r"D:\AI+钢铁4\research\dual_oof5_v1\remote_package\dataset.npz")
PARENT = Path(r"D:\AI+钢铁4\research\dual_oof5_v1\remote_package\parents_w07")
SEED = 20261005
TORCH_THREADS = 2
MAX_WORKERS = 10
SEGMENTS = 8
GROUP = 4
STEPS = 300


def wmape(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.abs(pred - y).sum(0) / np.maximum(np.abs(y).sum(0), 1e-12)


def seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed % (2**32 - 1)); torch.manual_seed(seed)


def features(x: np.ndarray, train_x: np.ndarray, view: str) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, np.float32); tx = np.asarray(train_x, np.float32)
    raw = x[:, :21]; traw = tx[:, :21]
    mu = np.nanmedian(traw, 0, keepdims=True); mad = np.nanmedian(np.abs(traw - mu), 0, keepdims=True)
    z = np.clip(np.nan_to_num((raw - mu) / np.maximum(1.4826 * mad, 1e-4)), -8, 8)
    e = 1e-4
    a = z[:, [0, 3, 5, 7, 10, 12, 14, 16, 18]]
    b = z[:, [1, 2, 4, 6, 8, 9, 11, 13, 15, 17, 19, 20]]
    d = np.column_stack([z[:, 11] / (np.abs(z[:, 1]) + np.abs(z[:, 2]) + e), z[:, 3] / (np.abs(z[:, 0]) + e), z[:, 19] / (np.abs(z[:, 5]) + np.abs(z[:, 10]) + e), z[:, 4] * z[:, 14], z[:, 17] / (np.abs(z[:, 18]) + e), z[:, 9] / (np.abs(z[:, 11]) + e), z[:, 8] / (np.abs(z[:, 11]) + e)])
    cat = np.column_stack([(x[:, 21] <= 1).astype(np.float32), (x[:, 21] > 1).astype(np.float32)])
    if view == "raw": out = np.column_stack([z, cat])
    elif view == "physical": out = np.column_stack([z, d, cat])
    else: out = np.column_stack([a, b, d, a[:, 0:1] * d[:, 0:1], b[:, 4:5] * d[:, 2:3], cat])
    return out.astype(np.float32), (mu, mad)


def encode(y: np.ndarray, p: np.ndarray, coord: str) -> np.ndarray:
    ly = np.log(np.maximum(y, 1e-4)); lp = np.log(np.maximum(p, 1e-4))
    if coord == "independent": return (ly - lp).astype(np.float32)
    if coord == "orthogonal":
        du = ly[:, 1] - lp[:, 1]; dv = (ly[:, 0] - .35 * ly[:, 1]) - (lp[:, 0] - .35 * lp[:, 1])
        return np.column_stack([du, dv]).astype(np.float32)
    dl = .5 * (ly[:, 0] + ly[:, 1]) - .5 * (lp[:, 0] + lp[:, 1]); dc = (ly[:, 1] - ly[:, 0]) - (lp[:, 1] - lp[:, 0])
    return np.column_stack([dl, dc]).astype(np.float32)


def decode(corr: np.ndarray, p: np.ndarray, coord: str) -> np.ndarray:
    lp = np.log(np.maximum(p, 1e-4))
    if coord == "independent": z = lp + corr
    elif coord == "orthogonal":
        du, dv = corr[:, 0], corr[:, 1]; z = np.column_stack([lp[:, 0] + dv + .35 * du, lp[:, 1] + du])
    else:
        dl, dc = corr[:, 0], corr[:, 1]; z = np.column_stack([lp[:, 0] + dl - .5 * dc, lp[:, 1] + dl + .5 * dc])
    return np.exp(np.clip(z, -2, 8)).astype(np.float64)


class GateNet(nn.Module):
    def __init__(self, dim: int, a: dict[str, Any]):
        super().__init__(); h = int(a["width"]); self.coord = a["coord"]; self.gate_type = a["gate"]
        if a["trunk"] == "shared":
            self.body = nn.Sequential(nn.Linear(dim, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU())
            self.head = nn.Linear(h, 2)
        else:
            self.body = nn.Sequential(nn.Linear(dim, h), nn.SiLU())
            self.heads = nn.ModuleList([nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1)) for _ in range(2)])
        self.trunk = a["trunk"]
        self.gate = nn.Linear(h, 1) if a["gate"] == "state" else None
        if self.gate is not None: nn.init.constant_(self.gate.bias, -2.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.body(x)
        if self.trunk == "shared": out = self.head(h)
        else: out = torch.cat([q(h) for q in self.heads], 1)
        g = torch.sigmoid(self.gate(h)) if self.gate is not None else torch.ones((len(x), 1), device=x.device)
        return float(self._bound) * g * torch.tanh(out)


ARCHES = [{"coord": c, "view": v, "trunk": t, "gate": g, "width": w, "bound": b}
          for c in ("independent", "orthogonal", "level_contrast")
          for v in ("raw", "physical", "cross")
          for t in ("shared", "split")
          for g in ("none", "state")
          for w in (24, 40)
          for b in (0.012, 0.025)]


def fit_worker(task):
    # 10 workers x 2 intra-op threads = exactly 20 requested worker threads.
    arch, xtr, ytr, ptr, xv, pv, seed, steps = task
    torch.set_num_threads(TORCH_THREADS); seed_all(int(seed))
    xa, _ = features(xtr, xtr, arch["view"]); xb, _ = features(xv, xtr, arch["view"])
    target = encode(ytr, ptr, arch["coord"])
    model = GateNet(xa.shape[1], arch); model._bound = float(arch["bound"])
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=3e-3)
    tx, ty = torch.tensor(xa), torch.tensor(target)
    for _ in range(int(steps)):
        opt.zero_grad(set_to_none=True); out = model(tx)
        loss = torch.nn.functional.smooth_l1_loss(out, ty, beta=0.02) + 0.03 * out.square().mean()
        loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.5); opt.step()
    with torch.inference_mode(): corr = model(torch.tensor(xb)).numpy()
    return {"pred": decode(corr, pv, arch["coord"]), "arch": arch, "train_loss": float(loss.detach())}


def update_policy(logits, opt, acts, old_lp, rewards):
    r = torch.tensor(rewards, dtype=torch.float32)
    if len(r) < 2 or float(r.std(unbiased=False)) < 1e-8: return {"skipped": True, "reason": "zero_variance"}
    adv = (r - r.mean()) / (r.std(unbiased=False) + 1e-8); lp = torch.log_softmax(logits, 0)[torch.tensor(acts)]
    ratio = torch.exp(lp - torch.tensor(old_lp)); clip = ratio.clamp(.8, 1.2)
    ent = torch.distributions.Categorical(logits=logits).entropy(); loss = -torch.minimum(ratio * adv, clip * adv).mean() - .004 * ent
    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_([logits], 1.0); opt.step()
    return {"skipped": False, "loss": float(loss.detach()), "entropy": float(ent.detach()), "advantages": adv.tolist(), "ratio": ratio.detach().tolist()}


def run_fold(dev: int, X: np.ndarray, y: np.ndarray):
    p = np.load(PARENT / f"dev{dev}" / "predictions.npz", allow_pickle=True)
    ti, vi, poof, pvalid = p["train_idx"].astype(int), p["valid_idx"].astype(int), p["train_oof"].astype(float), p["valid_pred"].astype(float)
    rg = np.random.default_rng(SEED + dev); perm = rg.permutation(len(ti)); cut = int(.8 * len(ti)); fp, vp = perm[:cut], perm[cut:]
    xtr, ytr, ptr = X[ti[fp]], y[ti[fp]], poof[fp]; xv, yv, pv = X[ti[vp]], y[ti[vp]], poof[vp]
    parent_inner = wmape(pv, yv); logits = torch.zeros(len(ARCHES), requires_grad=True); opt = torch.optim.Adam([logits], lr=.12)
    fails = 0; temperature = 1.0; forbidden: set[int] = set(); records = []; best = None
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for seg in range(SEGMENTS):
            l = logits.detach() / max(temperature, .25)
            if forbidden: l[list(forbidden)] = -torch.inf
            gen = torch.Generator().manual_seed(SEED + dev * 1000 + seg * 97)
            acts = torch.multinomial(torch.softmax(l, 0), GROUP, replacement=False, generator=gen).tolist()
            old_lp = torch.log_softmax(l, 0)[torch.tensor(acts)].tolist()
            tasks = [(ARCHES[a], xtr, ytr, ptr, xv, pv, SEED + dev * 10000 + seg * 100 + j, STEPS) for j, a in enumerate(acts)]
            outs = list(pool.map(fit_worker, tasks)); scored = []; rewards = []
            for a, o in zip(acts, outs):
                met = wmape(o["pred"], yv); gain = parent_inner - met; reward = float(np.min(gain) + .35 * np.mean(gain))
                q = {"action": a, "arch": ARCHES[a], "wmape": met.tolist(), "gain_vs_parent": gain.tolist(), "reward": reward, "train_loss": o["train_loss"]}; scored.append(q); rewards.append(reward)
                if best is None or reward > best["reward"]: best = q
            dual = any(np.all(np.asarray(q["gain_vs_parent"]) > 1e-5) for q in scored)
            if dual: fails = 0; temperature = .55
            else: fails += 1; temperature = 1.3; forbidden.update(acts)
            upd = update_policy(logits, opt, acts, old_lp, rewards)
            decision = "deepen" if dual else ("branch" if fails < 4 else "stop")
            rec = {"dev": dev, "segment": seg, "actions": acts, "old_logp": old_lp, "trials": scored, "update": upd, "decision": decision, "fails": fails, "temperature": temperature, "grammar_hash": hashlib.sha256(json.dumps(ARCHES, sort_keys=True).encode()).hexdigest()}
            records.append(rec); (ROOT / f"dev{dev}_segment_{seg}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
            if decision == "stop": break
    assert best is not None
    # Outer workers receive train labels and valid features only. Main process scores outer labels after predictions return.
    tasks = []
    for j in range(4): tasks.append((best["arch"], X[ti], y[ti], poof, X[vi], pvalid, SEED + 70000 + dev * 100 + j, STEPS))
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool: preds = [q["pred"] for q in pool.map(fit_worker, tasks)]
    pred = np.mean(preds, axis=0); base = wmape(pvalid, y[vi]); cand = wmape(pred, y[vi]); gain = base - cand
    out = {"dev": dev, "inner_parent_wmape": parent_inner.tolist(), "selected": best, "outer_parent_wmape": base.tolist(), "outer_candidate_wmape": cand.tolist(), "outer_gain": gain.tolist(), "both_positive": bool(np.all(gain > 1e-5)), "segments": len(records), "failed_segments": fails, "outer_labels_scored_in_main_only": True}
    (ROOT / f"dev{dev}_RESULT.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"); return out


def main():
    ROOT.mkdir(parents=True, exist_ok=True); seed_all(SEED); z = np.load(DATA, allow_pickle=True); X, y = z["X"].astype(np.float32), z["y"].astype(np.float32)
    source = {"schema": "trust_region_grpo_freeze_v1", "data_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(), "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "workers": MAX_WORKERS, "threads_per_worker": TORCH_THREADS, "effective_threads": MAX_WORKERS * TORCH_THREADS, "grammar_size": len(ARCHES), "official_feedback_used": False, "test_labels_used": False, "external_pretrained_used": False, "zip_created": False}
    (ROOT / "FREEZE.json").write_text(json.dumps(source, ensure_ascii=False, indent=2), encoding="utf-8")
    results = [run_fold(d, X, y) for d in range(3)]; all_pass = bool(all(q["both_positive"] for q in results))
    out = {"schema": "trust_region_grpo_result_v1", "status": "COMPLETED_DUAL_GATE" if all_pass else "COMPLETED_RESEARCH_ONLY_NO_GATE", "results": results, "all_three_dual_positive": all_pass, "candidate_zip_created": False, "source": source, "reflection": "The self-Dream policy was rewarded against same-fold parent gains. A failure means the bounded correction did not transfer on the sealed fold; it is retained as one valid branch failure and not converted into a submission."}
    (ROOT / "RESULT.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "REFLECTION.json").write_text(json.dumps({"schema": "trust_region_reflection_v1", "status": out["status"], "all_three_dual_positive": all_pass, "decisions": [{"dev": q["dev"], "segments": q["segments"], "failed_segments": q["failed_segments"], "outer_gain": q["outer_gain"]} for q in results], "why": "This branch adds a zero-gated bounded correction and parent-relative group reward after the from-scratch Dream branch failed. It preserves iron/time synchronization as the hard gate.", "next": "If this branch fails, change representation again; do not sweep the bound or reuse a failed recipe."}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": out["status"], "all_three_dual_positive": all_pass, "outer_gain": [q["outer_gain"] for q in results]}, ensure_ascii=False))


if __name__ == "__main__": main()
